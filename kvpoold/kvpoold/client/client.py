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

"""``KVPooldClient``: one engine process's side of the protocol with the pool server.

The client speaks in keys, request ids and positions; an engine adapter
translates its engine's calls into them. Every engine process makes a client:

- A GPU worker calls ``attach`` with its rank to learn where the region is, and
  closes the client. It needs no connection after that.
- The scheduler attaches with no rank and keeps the client for the engine's
  lifetime. Each call that reads or changes the pool's records goes to the
  server: ``lookup``, ``commit_hits``, ``prepare_load`` and ``prepare_store``
  wait for a reply; the other calls are notices.

Pins: a lookup pins nothing. ``commit_hits`` pins every key a request will load,
or none, so no other engine evicts them before this engine loads them.
``prepare_load`` keeps the pin for the copy, and the load's entry in
``complete_transfers`` releases it. The client counts each request's committed
keys, takes off the keys it loads, and releases the rest at ``end_step``, or at
once when the request commits again.

When the server does not answer or has forgotten this engine, the scheduler's
client is detached for good: every lookup misses and every store is skipped.
"""

import logging
from collections import Counter
from collections.abc import Iterable, Sequence

from kvpoold.api.v1 import (
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    CommitHits,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    FromServer,
    Leave,
    LoadSpec,
    Lookup,
    LookupOk,
    LookupResult,
    NoSpace,
    OffloadKey,
    PrepareLoad,
    PrepareStore,
    Refused,
    ReleaseHits,
    RequestFinished,
    ShmFileRegion,
    StoreSpec,
    UnknownClient,
)
from kvpoold.client.session import Session

logger = logging.getLogger(__name__)

DEFAULT_ATTACH_TIMEOUT_MS = 300_000
"""The first attach waits while the server creates and pre-faults the whole pool."""

DEFAULT_CALL_TIMEOUT_MS = 1000
"""How long the scheduler waits for one reply. The server answers in well under a
millisecond; a reply this late means the server is gone, and the step goes on
without the pool."""


class KVPooldClient:
    def __init__(
        self,
        address: str,
        client_id: str,
        kv_bytes_per_chunk: int,
        *,
        attach_timeout_ms: int = DEFAULT_ATTACH_TIMEOUT_MS,
        call_timeout_ms: int = DEFAULT_CALL_TIMEOUT_MS,
    ) -> None:
        """``client_id`` is the engine's id, the same in every process of the engine."""
        self.address = address
        self.client_id = client_id
        self.kv_bytes_per_chunk = kv_bytes_per_chunk
        self._attach_timeout_ms = attach_timeout_ms
        self._call_timeout_ms = call_timeout_ms
        self._session = Session(address)
        self._attached = False
        """Whether this is a scheduler's client, attached to the server now."""
        self._must_leave = False
        """Whether this is a scheduler's client whose attach was accepted, so it
        sends ``Leave`` on close even after it detached."""
        self._commits: dict[str, Counter[OffloadKey]] = {}
        """Each request's committed keys this step that are not loaded yet: the
        pins to release at the step's end."""

    @property
    def attached(self) -> bool:
        return self._attached

    def attach(self, rank: int | None) -> ShmFileRegion | None:
        """Attach this process: a GPU worker by its rank, the scheduler with no
        rank. Return the pool's region, or None when the server refuses or does
        not answer. A scheduler's client is attached from then on."""
        reply = self._session.call(
            Attach,
            timeout_ms=self._attach_timeout_ms,
            version=PROTOCOL_VERSION,
            client_id=self.client_id,
            rank=rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
        )
        if isinstance(reply, AttachOk):
            self._attached = self._must_leave = rank is None
            return reply.region
        if reply is None:
            warn_without_pool(f"no answer from {self.address} within {self._attach_timeout_ms} ms")
        elif isinstance(reply, Refused):
            warn_without_pool(f"the pool server refused the attach: {reply.reason}")
        else:
            warn_without_pool(f"the pool server answered the attach with {type(reply).__name__}")
        return None

    # --- Loads ------------------------------------------------------------------

    def lookup(self, req_id: str, key: OffloadKey) -> LookupResult:
        """One key of one request. It pins nothing."""
        if not self._attached:
            return "miss"
        reply = self._call(Lookup, req_id=req_id, key=key)
        if not isinstance(reply, LookupOk):
            return "miss"
        return reply.result

    def commit_hits(self, req_id: str, keys: Sequence[OffloadKey]) -> bool:
        """Pin every key the request will load, and return whether they were
        pinned. False when a key is no longer readable, when ``keys`` is empty,
        or when the client is detached.

        The request's earlier commit in this step, if any, is released, after the
        new one is pinned so a key in both stays pinned throughout."""
        keys = list(keys)
        replaced = self._commits.pop(req_id, None)
        committed = False
        if keys and self._attached:
            reply = self._call(CommitHits, req_id=req_id, keys=keys)
            if isinstance(reply, Committed):
                self._commits[req_id] = Counter(keys)
                committed = True
        if replaced is not None:
            self._release([replaced])
        return committed

    def prepare_load(self, req_id: str, keys: Sequence[OffloadKey], positions: Sequence[int | None]) -> list[int]:
        """The chunk ids of keys the request committed to this step, in the same order.

        Raises ``RuntimeError`` when the server does not prepare the load. The
        commit's pins hold the chunks, so the chunk ids cannot have changed, but
        the client keeps no copy of them, and an engine that cannot fail a load
        cannot go on correctly: it would compute on KV that was never loaded.
        """
        keys = list(keys)
        committed = self._commits.get(req_id, Counter())
        for key in keys:
            assert committed[key] > 0, f"{key!r} was not committed by {req_id} this step"
            committed[key] -= 1
        reply = self._call(PrepareLoad, req_id=req_id, keys=keys, positions=list(positions))
        if not isinstance(reply, LoadSpec):
            raise RuntimeError(f"the pool server did not prepare the load: {reply!r}")
        return reply.chunk_ids

    def end_step(self) -> None:
        """Release the step's committed keys that were not loaded. The step's last call."""
        commits, self._commits = list(self._commits.values()), {}
        self._release(commits)

    def _release(self, commits: Iterable[Counter[OffloadKey]]) -> None:
        """Release the pins the commits still hold, in one notice."""
        total: Counter[OffloadKey] = Counter()
        for commit in commits:
            total.update(commit)
        hits = [(key, count) for key, count in total.items() if count > 0]
        if hits:
            self._session.notify(ReleaseHits(hits=hits))

    # --- Stores -----------------------------------------------------------------

    def prepare_store(
        self, req_id: str, keys: Sequence[OffloadKey], positions: Sequence[int | None]
    ) -> StoreSpec | None:
        """The keys to store, their chunk ids and the keys to offer again; None
        when the store is skipped: the pool has no space, or the client is
        detached."""
        if not self._attached:
            return None
        reply = self._call(PrepareStore, req_id=req_id, keys=list(keys), positions=list(positions))
        if isinstance(reply, StoreSpec):
            return reply
        if not isinstance(reply, NoSpace):
            logger.warning("Skipped a store: the pool server answered %r", reply)
        return None

    # --- Completions -------------------------------------------------------------

    def complete_transfers(self, transfers: Sequence[CompletedTransfer]) -> None:
        """The jobs the engine's workers finished, in one notice. An empty list sends nothing."""
        if transfers:
            self._session.notify(CompleteTransfers(transfers=list(transfers)))

    # --- Requests and lifetime ----------------------------------------------------

    def request_finished(self, req_id: str) -> None:
        self._session.notify(RequestFinished(req_id=req_id))

    def close(self) -> None:
        """Close the connection. A scheduler's client whose attach was accepted
        first sends ``Leave``, which releases the engine's pins and fails its
        in-flight stores, so it must be closed only once no copy is running.

        It sends ``Leave`` even after it detached: a request that timed out may
        still have been served, leaving a pin or a write the client never
        counted, and ``Leave`` releases those too. A GPU worker's client sends
        nothing: its ``Leave`` would release the whole engine's pins."""
        if self._must_leave:
            self._session.notify(Leave())
            self._attached = self._must_leave = False
        self._session.close()

    # --- Talking to the server ---------------------------------------------------

    def _call(self, request_type: type, **fields) -> FromServer | None:
        """Send a request; on no reply, or on an answer that means the server does
        not know this engine, mark the client detached."""
        reply = self._session.call(request_type, timeout_ms=self._call_timeout_ms, **fields)
        if reply is None or isinstance(reply, UnknownClient):
            if self._attached:
                logger.warning(
                    "Serving without the shared CPU pool: the pool server did not answer or does not know this engine"
                )
            self._attached = False
        return reply


def warn_without_pool(reason: str) -> None:
    logger.warning("Serving without the shared CPU pool: %s", reason)
