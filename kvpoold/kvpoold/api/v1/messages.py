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

HEARTBEAT_IVL_MS = 2000
"""How often each side sends a ZMTP heartbeat on an idle connection."""
HEARTBEAT_TIMEOUT_MS = 4000
"""How long a side waits for a heartbeat's answer before it drops the connection,
so a crashed host or a lost network is noticed even though no close arrives."""

# OffloadKey: the block hash followed by the KV cache group index.
OffloadKey = bytes

LookupResult = Literal["miss", "hit", "hit_pending", "retry"]
"""Engine's LookupResult, by name. The server does not answer "retry": the engine's
client does, for a key whose answer it does not have yet."""

StoreTrigger = Literal["on_compute", "on_handoff"]
"""vLLM's StoreTrigger, by name: why the engine asks to store the keys. The API
module does not import vLLM, so the engine's adapter translates to and from it."""


class _Message(msgspec.Struct, tag=True, kw_only=True, frozen=True, array_like=True):
    pass


class _Call(_Message):
    """A request, or the reply to one; the reply repeats the request's ``call_id``."""

    call_id: int


# --- Requests, from engine processes ---------------------------------------


class Attach(_Call):
    """From every engine process: each GPU worker before it maps the region, and
    the engine's request connection after its workers have attached."""

    version: int
    client_id: str
    """Engine id."""
    rank: int | None
    """The GPU worker's rank; None on the engine's request connection."""
    kv_bytes_per_chunk: int
    """The bytes of one chunk across every rank of the engine. It must be the
    region's chunk size, the server's ``--kv-bytes-per-chunk``."""
    session_id: str = ""
    """A random id per client, which is also its connection's routing id, so the
    server still knows the session after the connection drops and comes back."""


class Lookup(_Call):
    """One key of one request. It pins nothing: a hit can be evicted before the
    request commits to it."""

    req_id: str
    key: OffloadKey


class CommitHits(_Call):
    """Engine's ``commit_hits``: every key the request's load will read. Either every
    key is readable and pinned for the request, or none is pinned. The pins are
    recorded under the request's ``call_id``, which ``PrepareLoad`` and
    ``Release`` name. No access is recorded until the request loads the
    keys."""

    req_id: str
    keys: list[OffloadKey]


class PrepareStore(_Call):
    req_id: str
    keys: list[OffloadKey]
    positions: list[int | None]
    """As in ``PrepareLoad``."""
    trigger: StoreTrigger
    """Why the engine stores the keys, as the engine's manager was told."""
    drain: bool = False
    """Engine's ``drain``: the store continues a finished request's tail, so the
    pool does not evict the request's own chunks to make room for it."""


# --- Notices, from engine processes ----------------------------------------


class PrepareLoad(_Message):
    """Engine's ``prepare_load``: the keys the request loads now, from its commit.
    The load reads the chunk ids that ``Committed`` returned, so the server sends
    nothing back; it records the load as a use of the keys. The commit's pin on
    each key carries the load, until the load's entry in ``CompleteTransfers``."""

    req_id: str
    keys: list[OffloadKey]
    positions: list[int | None]
    """Each key's end-token position, from the request's context in the engine; None
    when it has none. The engine's cache policies order a request's keys by it."""
    commit_call_id: int
    """The call id of the ``CommitHits`` whose pins the load reads."""


class CompletedTransfer(msgspec.Struct, kw_only=True, frozen=True, array_like=True):
    """One load or store job that every GPU worker of the engine has finished."""

    keys: list[OffloadKey]
    store: bool
    """True for a store, False for a load."""
    success: bool
    """False when a worker reported the job failed."""
    call_id: int | None = None
    """The call the job belongs to: the ``CommitHits`` a load came from, or the
    ``PrepareStore`` that reserved a store's chunks. The server completes only what
    that call holds, so a late completion cannot affect another call on the same
    keys. None if the client does not know the call."""


class CompleteTransfers(_Message):
    """Engine's ``on_step_end``: the jobs the engine's workers finished since the
    last one, in the order they were reported. A load's pins are released; a
    store's chunks become readable, or are dropped when it failed."""

    transfers: list[CompletedTransfer]


class RequestFinished(_Message):
    """Engine's ``on_request_finished``: the cache policy applies the request's
    accesses, which the pool server recorded from its calls."""

    req_id: str


class Release(_Message):
    """Free what the server holds for one of the engine's calls: the pins of a
    ``CommitHits`` that no load took, or the chunks a ``PrepareStore`` reserved
    that were not copied into. The call is named by its id, so it may be released
    before its reply arrives. A call the server holds nothing for is ignored."""

    call_id: int
    """The call id of the ``CommitHits`` or ``PrepareStore``."""


class Leave(_Message):
    """The engine is stopping and its copies have finished, so its pins are
    released and its writes fail."""


# --- Replies, from the pool server --------------------------------


class AttachOk(_Call):
    """The region, for every process. The engine's request connection maps nothing;
    it reads ``region.num_chunks``."""

    region: ShmFileRegion


class Refused(_Call):
    """A request that is not served: an attach of another protocol version or
    of another chunk size than the region's, or a request the server failed to
    handle."""

    reason: str


class LookupOk(_Call):
    result: LookupResult


class Committed(_Call):
    """Every key of a CommitHits is pinned for the request."""

    chunk_ids: list[int]
    """The chunk of each key, in the order of the request's keys. The pin keeps a
    chunk at its id until it is released, so the request's load reads these."""


class NotCommitted(_Call):
    """A key of a CommitHits is no longer readable, so none was pinned. Engine's
    ``commit_hits`` returns None, and the engine computes the tokens instead."""


class StoreSpec(_Call):
    """The keys to store and their chunk ids, in the same order, and the keys to
    offer again in a later step."""

    keys_to_store: list[OffloadKey]
    chunk_ids: list[int]
    keys_to_retry: list[OffloadKey]
    """Engine's ``keys_to_retry``: the offered keys the pool had no room for. Within
    a KV cache group, they are the offered keys from the first one that did not
    fit on, by position, including keys that are already stored."""


class NoSpace(_Call):
    """No chunks for a PrepareStore: the pool cannot evict enough. Engine's
    ``prepare_store`` returns None."""


class UnknownClient(_Call):
    """The sender has not attached to this pool server."""


class Reclaim(_Call):
    """Sent by the server when a commit's or store's lease ends, asking the engine
    to give it back. The only message the server sends unprompted.

    The engine answers with ``Release`` if it has not used the call's chunk ids
    yet, or if it does not know the call. If a load or copy is in progress, it
    sends nothing, and the completion frees the chunks."""

    call_id: int
    """The ``CommitHits`` or ``PrepareStore`` being reclaimed."""


# --- What each side decodes -------------------------------------------------

Request = Attach | Lookup | CommitHits | PrepareStore
"""Every message that gets a reply."""

Notice = PrepareLoad | CompleteTransfers | RequestFinished | Release | Leave
"""Every message that gets no reply."""

ToServer = Request | Notice
"""Every message the pool server receives."""


class Draining(_Call):
    """The pool server is stopping. The request it answers is not served, and the
    engine detaches: the shared pool is gone until it attaches again."""


class Probe(_Message):
    """Sent by the server to each attached scheduler once per sweep, to learn whether
    its connection is still there. The engine discards it."""


FromServer = (
    AttachOk
    | Refused
    | LookupOk
    | Committed
    | NotCommitted
    | StoreSpec
    | NoSpace
    | UnknownClient
    | Reclaim
    | Probe
    | Draining
)
"""Every message an engine process receives."""
