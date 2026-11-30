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

LookupResult = Literal["miss", "hit", "hit_pending"]
"""vLLM's LookupResult, by name."""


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
    """One key of one request. A hit is pinned for the request."""

    req_id: str
    key: OffloadKey


class PrepareLoad(_Call):
    """Keys the request got as hits this step and now loads. Each one's pin from
    its lookup carries the load."""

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


class CompleteLoad(_Message):
    keys: list[OffloadKey]


class CompleteStore(_Message):
    keys: list[OffloadKey]
    success: bool


class RequestFinished(_Message):
    """vLLM's ``on_request_finished``: the cache policy applies the request's
    accesses, which the pool server recorded from its calls."""

    req_id: str


class ReleaseHits(_Message):
    """At the end of a step: the step's hits that were not loaded."""

    hits: list[tuple[OffloadKey, int]]
    """(key, count): a key hit by several requests is released once per hit."""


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
    holds no pin on."""

    reason: str


class LookupOk(_Call):
    result: LookupResult


class LoadSpec(_Call):
    """The chunk ids for the keys of a PrepareLoad, in the same order."""

    chunk_ids: list[int]


class StoreSpec(_Call):
    """The keys to store and their chunk ids, in the same order."""

    keys_to_store: list[OffloadKey]
    chunk_ids: list[int]


class NoSpace(_Call):
    """No chunks for a PrepareStore: the pool cannot evict enough. vLLM's
    ``prepare_store`` returns None."""


class UnknownClient(_Call):
    """The sender has not attached to this pool server."""


# --- What each side decodes -------------------------------------------------

Request = Attach | Lookup | PrepareLoad | PrepareStore
"""Every message that gets a reply."""

Notice = CompleteLoad | CompleteStore | RequestFinished | ReleaseHits | Leave
"""Every message that gets no reply."""

ToServer = Request | Notice
"""Every message the pool server receives."""

FromServer = AttachOk | Refused | LookupOk | LoadSpec | StoreSpec | NoSpace | UnknownClient
"""Every message an engine process receives."""
