# Copyright 2025 The llm-d Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Messages between engine processes and the pool server.

Every message is a tagged msgspec Struct, so the decoder maps the tag on the
wire to its class. Each engine process sends them on its own DEALER to the
pool server's ROUTER.

- Requests get exactly one reply. A request carries a ``call_id`` that its reply
  repeats, so a reply that arrives after its request timed out is not taken for
  the reply to a later request.
- Notices get no reply.
- Any request can be answered with ``UnknownClient`` instead of its usual reply.
"""

from typing import Literal

import msgspec

from kvpoold.api.v1.region import ShmFileRegion

PROTOCOL_VERSION = 1

# vLLM's OffloadKey: the block hash followed by the KV cache group index.
OffloadKey = bytes

LookupResult = Literal["miss", "hit", "hit_pending", "retry"]
"""vLLM's LookupResult, by name. The server does not answer "retry": the engine's
client does, for a key whose answer it does not have yet."""


class _Message(msgspec.Struct, tag=True, kw_only=True, frozen=True, array_like=True):
    pass


class _Call(_Message):
    """A request, or the reply to one; the reply repeats the request's ``call_id``."""

    call_id: int


# --- Requests, from engine processes ---------------------------------------


class Attach(_Call):
    """From every engine process: each GPU worker before it maps the region, and
    the scheduler after its workers have attached."""

    version: int
    client_id: str
    """vLLM's engine id."""
    rank: int | None
    """The GPU worker's rank; None for the scheduler."""
    kv_bytes_per_chunk: int
    """The bytes of one chunk across every rank of the engine. The first worker's
    attach fixes the region's row stride to it."""


class Lookup(_Call):
    """One key of one request. It pins nothing: a hit can be evicted before the
    request commits to it."""

    req_id: str
    key: OffloadKey


class CommitHits(_Call):
    """vLLM's ``commit_hits``: every key the request's load will read. Either every
    key is readable and pinned for the request, or none is pinned. No access is
    recorded until the request loads the keys."""

    req_id: str
    keys: list[OffloadKey]


class PrepareLoad(_Call):
    """Keys the request committed to this step and now loads. Each one's pin from
    its commit carries the load."""

    req_id: str
    keys: list[OffloadKey]
    positions: list[int | None]
    """Each key's end-token position, from the request's context in vLLM; None
    when it has none. vLLM's cache policies order a request's keys by it."""


class PrepareStore(_Call):
    req_id: str
    keys: list[OffloadKey]
    positions: list[int | None]
    """As in ``PrepareLoad``."""


# --- Notices, from engine processes ----------------------------------------


class CompletedTransfer(msgspec.Struct, kw_only=True, frozen=True, array_like=True):
    """One load or store job that every GPU worker of the engine has finished."""

    keys: list[OffloadKey]
    store: bool
    """True for a store, False for a load."""
    success: bool
    """False when a worker reported the job failed."""


class CompleteTransfers(_Message):
    """vLLM's ``on_step_end``: the jobs the engine's workers finished since the
    last one, in the order they were reported. A load's pins are released; a
    store's chunks become readable, or are dropped when it failed."""

    transfers: list[CompletedTransfer]


class RequestFinished(_Message):
    """vLLM's ``on_request_finished``: the cache policy applies the request's
    accesses, which the pool server recorded from its calls."""

    req_id: str


class ReleaseHits(_Message):
    """Committed hits that will not be loaded: at the end of a step, the step's
    committed keys that were not loaded, and at once, the keys of a commit the
    engine dropped."""

    hits: list[tuple[OffloadKey, int]]
    """(key, count): a key committed by several requests is released once per commit."""


class Leave(_Message):
    """The engine is stopping and its copies have finished, so its pins are
    released and its writes fail."""


# --- Replies, from the pool server --------------------------------


class AttachOk(_Call):
    """The region, for every process. The scheduler maps nothing; it reads
    ``region.num_chunks``."""

    region: ShmFileRegion


class Refused(_Call):
    """A request that is not served: an attach of another protocol version, a
    scheduler's attach before any worker of the pool has attached, an attach
    when the region cannot be created, or a PrepareLoad of a key the client
    did not commit to."""

    reason: str


class LookupOk(_Call):
    result: LookupResult


class Committed(_Call):
    """Every key of a CommitHits is pinned for the request."""


class NotCommitted(_Call):
    """A key of a CommitHits is no longer readable, so none was pinned. vLLM's
    ``commit_hits`` returns None, and the engine computes the tokens instead."""


class LoadSpec(_Call):
    """The chunk ids for the keys of a PrepareLoad, in the same order."""

    chunk_ids: list[int]


class StoreSpec(_Call):
    """The keys to store and their chunk ids, in the same order, and the keys to
    offer again in a later step."""

    keys_to_store: list[OffloadKey]
    chunk_ids: list[int]
    keys_to_retry: list[OffloadKey]
    """vLLM's ``keys_to_retry``: the offered keys the pool had no room for. Within
    a KV cache group, they are the offered keys from the first one that did not
    fit on, by position, including keys that are already stored."""


class NoSpace(_Call):
    """No chunks for a PrepareStore: the pool cannot evict enough. vLLM's
    ``prepare_store`` returns None."""


class UnknownClient(_Call):
    """The sender has not attached to this pool server."""


# --- What each side decodes -------------------------------------------------

Request = Attach | Lookup | CommitHits | PrepareLoad | PrepareStore
"""Every message that gets a reply."""

Notice = CompleteTransfers | RequestFinished | ReleaseHits | Leave
"""Every message that gets no reply."""

ToServer = Request | Notice
"""Every message the pool server receives."""

FromServer = AttachOk | Refused | LookupOk | Committed | NotCommitted | LoadSpec | StoreSpec | NoSpace | UnknownClient
"""Every message an engine process receives."""
