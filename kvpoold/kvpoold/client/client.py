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

A GPU worker uses the client only to attach and learn where the region is. The
engine's request connection keeps it for the engine's lifetime, and sends it
every call that reads or changes the pool's records.

Most calls are async: The client sends the request, tells the
engine "not yet", and answers from the reply when the engine asks again in a
later step:

- Loads: a key the server has as readable answers "hit_pending" until the
  request's commit has pinned it. The engine commits, and waits; once the pins
  arrive, the key answers "hit", and ``prepare_load`` returns the chunk ids the
  commit's reply gave.
- Stores: the first offer of keys is answered "retry every key". The next offer
  of the same keys is answered from the async reply from the server.
  A store the engine will not offer again waits for its reply instead.

A commit holds pins on the server, and a store holds the chunks it reserved.
When the engine drops either, the client sends ``Release`` with its call id,
even before its reply arrives. A store that waits for its reply and does not
get one may have reserved chunks all the same, so the client releases its call
too before detaching.

A commit lives until the request loads it, or until the step in which vLLM stops
keeping the request's plan live, whichever comes first.

When the server does not answer or does not know this engine, the client
detaches, and the engine serves without the pool. A scheduler's client then
attaches again at a step boundary once a server is back, as long as that server
serves the region its workers mapped. An engine whose server comes back with a
new region stays detached until it restarts.
"""

import logging
import secrets
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import msgspec

from kvpoold.api.v1 import (
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    CommitHits,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    Draining,
    FromServer,
    Leave,
    Lookup,
    LookupOk,
    LookupResult,
    NoSpace,
    NotCommitted,
    OffloadKey,
    PrepareLoad,
    PrepareStore,
    Refused,
    Release,
    RequestFinished,
    ShmFileRegion,
    StoreSpec,
    StoreTrigger,
    UnknownClient,
)
from kvpoold.client.session import Session

logger = logging.getLogger(__name__)

DEFAULT_ATTACH_TIMEOUT_MS = 300_000
"""Long enough for a server that is still pre-faulting the pool."""

DEFAULT_CALL_TIMEOUT_MS = 10000
"""How long a call waits for its reply before the client detaches."""

DEFAULT_SUBMIT_TIMEOUT_MS = 60_000
"""How long a request sent without waiting may stay unanswered before the client detaches."""

REATTACH_INTERVAL_S = 5.0
"""How long a detached scheduler waits before each attempt to attach again."""

DETACH_FLUSH_MS = 100
"""How long the session a detach closes may take to send what it queued, such as
a timed-out store's ``Release``. Short, since the scheduler waits for it."""


@dataclass(frozen=True)
class StorePlan:
    """The answer to an offer of keys to store, in the engine's terms."""

    keys_to_store: list[OffloadKey]
    """The keys to copy now, in the order of ``chunk_ids``."""
    chunk_ids: list[int]
    """The chunk each key to store is copied into."""
    keys_to_retry: list[OffloadKey]
    """The offered keys the engine offers again in a later step. In each KV cache
    group, they are the offered keys from the first one not stored onward, by
    position."""


class _NotSent(Exception):
    """A request could not be sent: no server is connected, or the connection's
    send queue is full."""


@dataclass
class _Submission:
    """A request sent without waiting for its reply. The reply is set when it arrives."""

    call_id: int
    reply: FromServer | None = None


@dataclass
class _Commit:
    """A request's commit, from its ``CommitHits`` until the engine drops it."""

    submission: _Submission
    """Its ``CommitHits``."""
    keys: list[OffloadKey]
    """The committed keys."""
    to_load: set[OffloadKey]
    """The committed keys the request has not loaded yet.
    once."""
    loaded: bool = False
    """Whether the request loaded from it."""

    @property
    def pinned(self) -> bool:
        """Whether the server pinned the keys, as the reply says."""
        return isinstance(self.submission.reply, Committed)

    def has_pinned(self, key: OffloadKey) -> bool:
        """Whether the server pinned ``key`` for this commit, so the request can load it."""
        return self.pinned and key in self.keys

    @property
    def refused(self) -> bool:
        """Whether the reply arrived and pinned nothing."""
        return self.submission.reply is not None and not self.pinned

    def answers(self, keys: list[OffloadKey]) -> bool:
        """Whether a new commit to ``keys`` can reuse this commit, instead of sending
        another ``CommitHits``. It can when every key in ``keys`` is one of this
        commit's keys that the request has not loaded yet, so this commit's pins
        (or the pins its reply will bring) are enough for them."""
        return self.to_load.issuperset(keys)

    @property
    def chunk_ids(self) -> dict[OffloadKey, int]:
        """Each committed key's chunk id, from the reply."""
        assert isinstance(self.submission.reply, Committed)
        return dict(zip(self.keys, self.submission.reply.chunk_ids, strict=True))


class _Candidate(NamedTuple):
    """One key the engine asked to store."""

    position: int | None
    """Its end-token position in the request, or None."""
    group: int
    """Its KV cache group index, as the engine gives it."""


@dataclass
class _Store:
    """A request's store sent without waiting, until its reply answers an offer or
    the engine drops it."""

    submission: _Submission
    """Its ``PrepareStore``."""
    candidates: dict[OffloadKey, _Candidate]
    """The keys the engine asked to store."""

    def answers(self, candidates: dict[OffloadKey, _Candidate]) -> bool:
        """Whether the reply to this store can also be used for the engine's new
        call with ``candidates``.

        It can when ``candidates`` has every one of this store's candidates, and each
        key it adds comes after all of this store's candidates in the same KV cache group.
        ``prepare_store`` then stores what the reply reserved, and tells the engine to
        retry the added keys too. vLLM's connector requires that, in each group, no key
        to store comes after a key to retry, by position. The added keys come after
        every earlier key, so adding them to the keys to retry keeps that true."""
        if not self.candidates.keys() <= candidates.keys():
            return False
        added = [candidate for key, candidate in candidates.items() if key not in self.candidates]
        if not added:
            return True
        last: dict[int, int] = {}
        for candidate in self.candidates.values():
            if candidate.position is None:
                return False
            last[candidate.group] = max(last.get(candidate.group, candidate.position), candidate.position)
        for candidate in added:
            if candidate.position is None:
                return False
            group_last = last.get(candidate.group)
            if group_last is not None and candidate.position <= group_last:
                return False
        return True


class KVPooldClient:
    def __init__(
        self,
        address: str,
        client_id: str,
        kv_bytes_per_chunk: int,
        *,
        attach_timeout_ms: int = DEFAULT_ATTACH_TIMEOUT_MS,
        call_timeout_ms: int = DEFAULT_CALL_TIMEOUT_MS,
        submit_timeout_ms: int = DEFAULT_SUBMIT_TIMEOUT_MS,
    ) -> None:
        """``client_id`` is the engine's id, shared by all of the engine's processes."""
        self.address = address
        self.client_id = client_id
        self.kv_bytes_per_chunk = kv_bytes_per_chunk
        self._attach_timeout_ms = attach_timeout_ms
        self._call_timeout_ms = call_timeout_ms
        self._submit_timeout_ms = submit_timeout_ms
        self.session_id = secrets.token_hex(8)
        """This client's session, which the server knows by its routing id."""
        self._session = Session(address, self.session_id.encode())
        self._attached = False
        """Whether this is the engine's request connection and is attached now."""
        self._region_id: bytes | None = None
        """The region of the first accepted scheduler attach. A re-attach is
        accepted only to the same region: the workers mapped its files."""
        self._must_leave = False
        """Whether ``close`` sends ``Leave``: the current session's scheduler
        attach was accepted."""
        self._waiting = False
        """Whether the client is detached and tries to attach again. A scheduler
        that is neither attached nor waiting has given up: its first attach
        failed, or a server came back with another region."""
        self._reattach_call_id: int | None = None
        """The re-attach's submitted ``Attach``, until its reply is read."""
        self._reattach_not_before = 0.0
        """When the next re-attach attempt may start."""
        self._submissions: dict[int, _Submission] = {}
        """Submissions waiting for their reply, by call id."""
        self._lookups: dict[str, dict[OffloadKey, _Submission | LookupResult]] = {}
        """Each request's looked-up keys, to the server's answer, or to the lookup's
        submission while it is in flight. Kept until the request finishes."""
        self._commits: dict[str, _Commit] = {}
        """Each request's current commit."""
        self._stores: dict[str, _Store] = {}
        """Each request's store that waits for the engine's next offer."""
        self._requests_by_call: dict[int, str] = {}
        """The request of each commit in ``_commits`` and store in ``_stores``, by call
        id, so a ``Reclaim`` finds its call without a scan. Kept in step by
        ``_forget_commit`` and ``_forget_store``."""
        self._reclaimed: set[str] = set()
        """Requests whose commit the server reclaimed before the engine loaded it.
        Their next ``commit_hits`` returns False, so vLLM recomputes the tokens."""
        self._loading: dict[str, int] = {}
        """Requests with a load in progress, to the call id of the commit it loads
        from. The load's completion sends this call id. A request has at most one
        load at a time."""
        self._hands_out: dict[int, tuple[str, set[OffloadKey]]] = {}
        """Stores the engine is copying, by call id, to the request and the keys not
        yet completed. A ``Reclaim`` for one of these is ignored, since a worker may
        still be writing its chunks."""

    @property
    def attached(self) -> bool:
        """Whether this is the engine's request connection and is attached now."""
        return self._attached

    def attach(self, rank: int | None) -> ShmFileRegion | None:
        """Attach to the server, and return the pool's region, or None if the server
        refuses or does not answer. A GPU worker passes its rank; the engine's request
        connection passes None, and stays attached.

        A scheduler whose first attach fails never attaches: its workers waited
        for the server just as long and serve without it for good."""
        _, reply = self._session.call(Attach, timeout_ms=self._attach_timeout_ms, **self._attach_fields(rank))
        if isinstance(reply, AttachOk):
            if rank is None and not self._accept_attach(reply.region):
                return None
            return reply.region
        warn_without_pool(self._attach_failure(reply))
        return None

    def _attach_fields(self, rank: int | None) -> dict:
        return {
            "version": PROTOCOL_VERSION,
            "client_id": self.client_id,
            "rank": rank,
            "kv_bytes_per_chunk": self.kv_bytes_per_chunk,
            "session_id": self.session_id,
        }

    def _attach_failure(self, reply: FromServer | None) -> str:
        """Why an attach that got this reply failed."""
        if reply is None:
            return f"no answer from {self.address} within {self._attach_timeout_ms} ms"
        if isinstance(reply, Refused):
            return f"the pool server refused the attach: {reply.reason}"
        return f"the pool server answered the attach with {type(reply).__name__}"

    def _accept_attach(self, region: ShmFileRegion) -> bool:
        """Record an accepted scheduler attach. Return whether the client is
        attached: False for a server serving another region, which the workers
        did not map."""
        # The server accepted the attach on this session, so close() sends it
        # Leave even when the client does not use the pool.
        self._must_leave = True
        self._waiting = False
        if self._region_id is not None and region.region_id != self._region_id:
            # Attaching would read and write files that hold no pool. Only a
            # restart of the engine maps the new region.
            logger.warning(
                "Serving without the shared CPU pool: the pool server at %s serves another region, "
                "so the engine must restart to use the pool",
                self.address,
            )
            return False
        self._region_id = region.region_id
        self._attached = True
        return True

    def _step_reattach(self) -> None:
        """At a step boundary: advance the re-attach, without waiting.

        Every ``REATTACH_INTERVAL_S``, a detached client submits ``Attach``,
        which is not sent while no server is connected, and reads the reply at a
        later step boundary. The server binds its socket only after its pool
        exists, so a connection means it can answer. A failed attempt opens a new
        session for the next one."""
        if not self._waiting:
            return
        if self._reattach_call_id is None:
            if time.monotonic() >= self._reattach_not_before:
                self._reattach_call_id = self._session.submit(
                    Attach, self._attach_timeout_ms, **self._attach_fields(None)
                )
            return
        if self._session.lost():
            reason = "the connection to the pool server was lost"
        else:
            replies = self._session.take_replies()
            if self._reattach_call_id not in replies:
                return
            reply = replies[self._reattach_call_id]
            if isinstance(reply, AttachOk):
                self._reattach_call_id = None
                if self._accept_attach(reply.region):
                    logger.info("Attached to the pool server again")
                return
            reason = self._attach_failure(reply)
        logger.debug("Could not attach to the pool server again: %s", reason)
        self._new_session()

    # --- Loads ------------------------------------------------------------------

    def lookup(self, req_id: str, key: OffloadKey) -> LookupResult:
        """The answer for one of the request's keys. Never waits for the server.

        A key answers "retry" until the server's reply arrives. A readable key
        answers "hit_pending" until the request's commit has pinned it, so the
        engine commits to it and waits for the pin.
        """
        if not self._ready():
            return "miss"
        try:
            result = self._lookup_result(req_id, key)
        except _NotSent:
            self._detach("a Lookup could not be sent")
            return "miss"
        commit = self._commits.get(req_id)
        if result == "hit" and not (commit and commit.has_pinned(key)):
            return "hit_pending"
        return result

    def _lookup_result(self, req_id: str, key: OffloadKey) -> LookupResult:
        """The server's answer for the key, or "retry" while the lookup is in flight.
        Sends the lookup if there is none yet. A "hit_pending" is not kept, so the
        next call asks again: the chunk may be readable by then."""
        lookups = self._lookups.setdefault(req_id, {})
        entry = lookups.get(key)
        if entry is None:
            lookups[key] = self._submit(Lookup, req_id=req_id, key=key)
            return "retry"
        if isinstance(entry, _Submission):
            if entry.reply is None:
                return "retry"
            entry = lookups[key] = entry.reply.result if isinstance(entry.reply, LookupOk) else "miss"
        if entry == "hit_pending":
            del lookups[key]
        return entry

    def commit_hits(self, req_id: str, keys: Sequence[OffloadKey]) -> bool:
        """Commit the request to loading ``keys``, and return whether the commit is
        accepted: the request's current commit covers the keys, or a new one is
        sent. The keys answer "hit_pending" until the server pins them.

        Return False, and the engine computes the tokens, if the server refused
        the keys, ``keys`` is empty, or the client is detached. A commit to other
        keys releases the request's previous commit.
        """
        if not self._ready():
            return False
        keys = list(keys)
        if not keys:
            self._drop_commit(req_id)
            return False
        if req_id in self._reclaimed:
            # The server freed this request's chunks, so its tokens are computed
            # again. One answer is enough: a later commit may ask afresh.
            self._reclaimed.discard(req_id)
            return False
        commit = self._commits.get(req_id)
        if commit is not None and commit.answers(keys):
            if not commit.refused:
                # Pinned, or its reply is on its way.
                return True
            # The server pinned none of them, so the engine computes them.
            if not isinstance(commit.submission.reply, NotCommitted):
                logger.warning("The pool server answered a commit %r", commit.submission.reply)
            # Commit refused
            self._forget_commit(req_id)
            return False
        try:
            submission = self._submit(CommitHits, req_id=req_id, keys=keys)
        except _NotSent:
            self._detach("a CommitHits could not be sent")
            return False
        # Released only after the new commit is sent, so the server pins a key in
        # both before it releases it.
        self._drop_commit(req_id)
        self._commits[req_id] = _Commit(submission=submission, keys=keys, to_load=set(keys))
        self._requests_by_call[submission.call_id] = req_id
        return True

    def prepare_load(
        self, req_id: str, keys: Sequence[OffloadKey], positions: Sequence[int | None]
    ) -> list[int] | None:
        """The chunk ids of ``keys``, in the same order, from the request's commit.
        A ``PrepareLoad`` notice tells the server, which moves the keys' pins from
        the commit to the load.

        Returns None if the client is detached, or if the request's commit is
        gone (a re-attach dropped it, or a ``Reclaim`` released it): the server may
        no longer hold the pins, so the chunks may hold other KV by now, and the
        load must fail.
        """
        # A deferred load runs steps after its commit: apply a lost connection and
        # the reclaims that arrived since, which may drop the commit.
        if not self._ready():
            return None
        commit = self._commits.get(req_id)
        if commit is None or not commit.pinned:
            return None
        keys = list(keys)
        for key in keys:
            assert key in commit.to_load, f"{key!r} was not committed by {req_id}, or was loaded already"
            commit.to_load.remove(key)
        commit.loaded = True
        self._loading[req_id] = commit.submission.call_id
        self._session.notify(
            PrepareLoad(req_id=req_id, keys=keys, positions=list(positions), commit_call_id=commit.submission.call_id)
        )
        chunk_ids = commit.chunk_ids
        return [chunk_ids[key] for key in keys]

    def end_step(self, live_req_ids: Iterable[str]) -> None:
        """Called last in each step, with the ids of the requests whose commit vLLM
        keeps live into the next one: those it scheduled, and those whose load it
        accepted but deferred. Releases what each commit loaded in this step did not
        load, and forgets the commits the server refused.

        A commit of a request that is not live is released once its reply has
        arrived. vLLM will not load it, and its pins stop every engine on the node
        from evicting its chunks.

        A commit whose reply has not arrived is kept. Until the reply arrives, its
        keys answer "hit_pending", so vLLM skips the request and it is not live.
        Dropping the commit then would make vLLM commit again in every step.

        Stores are kept. A store's reserved chunks wait for vLLM to offer the same
        keys again in a later step, and only then does vLLM copy into them.

        Last, it may attach again. That is a step boundary, so the step either ran
        attached throughout or not at all."""
        live = set(live_req_ids)
        for req_id, commit in list(self._commits.items()):
            waiting = commit.submission.reply is None
            if commit.loaded or commit.refused or (req_id not in live and not waiting):
                self._drop_commit(req_id)
        self._step_reattach()

    # --- Stores -----------------------------------------------------------------

    def prepare_store(
        self,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
        groups: Sequence[int],
        trigger: StoreTrigger,
        deferrable: bool = False,
        drain: bool = False,
    ) -> StorePlan | None:
        """Ask the server where to store a request's keys. Return the keys to copy
        now with their chunk ids, and the keys to offer again later; or None if
        nothing is stored: the pool has no room, or the client is detached.

        ``positions`` and ``groups`` give each key's end-token position and its KV
        cache group index, as the engine gives them.

        ``trigger`` is why the engine stores the keys, which the server passes on to
        its manager.

        ``deferrable``: the engine offers the keys again when told to retry, so the
        client does not wait. The first offer returns "retry every key", and a later
        offer of the same keys gets the server's reply. Otherwise the client waits
        for the reply.

        ``drain``: the keys are a finished request's last chunks. The server does
        not evict the request's earlier chunks to make room for them.
        """
        if not self._ready():
            return None
        keys, positions = list(keys), list(positions)
        if not deferrable:
            return self._store_now(req_id, keys, positions, trigger, drain)
        candidates = {
            key: _Candidate(position, group) for key, position, group in zip(keys, positions, groups, strict=True)
        }
        store = self._stores.get(req_id)
        if store is not None:
            if store.answers(candidates):
                reply = store.submission.reply
                if reply is None:
                    # The reply is on its way: the next offer gets it.
                    return _defer_all(keys)
                # If got reply from server:
                self._forget_store(req_id)
                if isinstance(reply, StoreSpec):
                    if reply.keys_to_store:
                        self._hands_out[store.submission.call_id] = (req_id, set(reply.keys_to_store))
                    added = [key for key in keys if key not in store.candidates]
                    return StorePlan(
                        keys_to_store=reply.keys_to_store,
                        chunk_ids=reply.chunk_ids,
                        # The added keys are retried after the reply's own.
                        keys_to_retry=reply.keys_to_retry + added,
                    )
                if not isinstance(reply, NoSpace):
                    logger.warning("Skipped a store: the pool server answered %r", reply)
                return None
            # Released before the new store is sent, so the server can reserve
            # those keys' chunks again for it.
            self._drop_store(req_id)
        try:
            submission = self._submit(
                PrepareStore, req_id=req_id, keys=keys, positions=positions, trigger=trigger, drain=drain
            )
        except _NotSent:
            self._detach("a PrepareStore could not be sent")
            return None
        self._stores[req_id] = _Store(submission=submission, candidates=candidates)
        self._requests_by_call[submission.call_id] = req_id
        return _defer_all(keys)

    def _store_now(
        self, req_id: str, keys: list[OffloadKey], positions: list[int | None], trigger: StoreTrigger, drain: bool
    ) -> StorePlan | None:
        """Send the store, and wait for its reply."""
        call_id, reply = self._session.call(
            PrepareStore,
            timeout_ms=self._call_timeout_ms,
            req_id=req_id,
            keys=keys,
            positions=positions,
            trigger=trigger,
            drain=drain,
        )
        if reply is None:
            # The server may have reserved chunks for the store all the same: it
            # records them under the call's id, so release them before detaching.
            self._release(call_id, reply)
            self._detach(f"no reply to the PrepareStore of call {call_id} within {self._call_timeout_ms} ms")
            return None
        if isinstance(reply, UnknownClient | Draining):
            self._detach(f"the server answered a PrepareStore with {type(reply).__name__}")
            return None
        if isinstance(reply, StoreSpec):
            # A plan that stores nothing is never completed, so it is not kept.
            if reply.keys_to_store:
                self._hands_out[reply.call_id] = (req_id, set(reply.keys_to_store))
            return StorePlan(
                keys_to_store=reply.keys_to_store, chunk_ids=reply.chunk_ids, keys_to_retry=reply.keys_to_retry
            )
        if not isinstance(reply, NoSpace):
            logger.warning("Skipped a store: the pool server answered %r", reply)
        return None

    # --- Completions -------------------------------------------------------------

    def complete_transfers(self, transfers: Sequence[tuple[str, CompletedTransfer]]) -> None:
        """Tell the server, in one notice, which transfers the workers finished.
        Each comes with the id of its request, which the client uses to find the
        transfer's call id."""
        if not transfers:
            return
        sent: list[CompletedTransfer] = []
        for req_id, transfer in transfers:
            call_id = self._finish_store(req_id, transfer.keys) if transfer.store else self._loading.pop(req_id, None)
            sent.append(msgspec.structs.replace(transfer, call_id=call_id))
        self._session.notify(CompleteTransfers(transfers=sent))

    def _finish_store(self, req_id: str, keys: list[OffloadKey]) -> int | None:
        """Find the request's store whose plan holds ``keys``, remove those keys from
        it, and return its call id. None if no plan of the request holds them.

        Stores are matched by request and key, not by request alone, because a
        request can have several stores in progress. If two of its plans hold the
        same key, the older one is taken. The request keeps a completion that
        vLLM reports after a re-attach, for a copy started before it, from
        finishing another request's store of the same key."""
        for call_id, (owner, held) in self._hands_out.items():
            if owner == req_id and held.issuperset(keys):
                held.difference_update(keys)
                if not held:
                    del self._hands_out[call_id]
                return call_id
        return None

    # --- Requests and lifetime ----------------------------------------------------

    def release_preempted(self, req_ids: Iterable[str]) -> None:
        """Release the commits and stores of preempted requests."""
        for req_id in req_ids:
            self._drop_commit(req_id)
            self._drop_store(req_id)

    def request_finished(self, req_id: str) -> None:
        """Forget the request, release its commit and store, and tell the server it
        finished."""
        self._lookups.pop(req_id, None)
        self._reclaimed.discard(req_id)
        self._drop_commit(req_id)
        self._drop_store(req_id)
        self._session.notify(RequestFinished(req_id=req_id))

    def close(self) -> None:
        """Close the connection. Call it only once the workers stopped copying.

        A request connection whose current session's attach was accepted first
        sends ``Leave``, so the server releases everything the engine holds on
        it. That includes a session that reached a server with another region,
        which the client keeps but does not use. A session a detach closed sent
        none (see ``_detach``). A GPU worker sends nothing, since its ``Leave``
        would release the whole engine's state.
        """
        if self._must_leave:
            self._session.notify(Leave())
            self._attached = self._must_leave = False
        self._waiting = False
        self._session.close()

    # --- Submissions and their release ---------------------------------------------

    def _submit(self, request_type: type, **fields) -> _Submission:
        """Send a request without waiting for its reply, and record its submission.
        Raises ``_NotSent`` if it could not be sent."""
        call_id = self._session.submit(request_type, self._submit_timeout_ms, **fields)
        if call_id is None:
            raise _NotSent
        submission = self._submissions[call_id] = _Submission(call_id)
        return submission

    def _ready(self) -> bool:
        """Apply the replies that arrived, and return whether the client is attached.
        A lost connection detaches it: the server is gone, and so are its records."""
        if self._attached and self._session.lost():
            self._detach("the connection to the server dropped")
        if self._attached:
            self._collect()
            self._answer_reclaims()
        return self._attached

    def _answer_reclaims(self) -> None:
        """Answer every ``Reclaim`` that has arrived."""
        for reclaim in self._session.take_reclaims():
            self._answer_reclaim(reclaim.call_id)

    def _answer_reclaim(self, call_id: int) -> None:
        """Answer a ``Reclaim`` for a commit or a store.

        - If the engine has not used the call's chunk ids yet, release the call and
          forget it, so the engine never uses ids the server is about to free.
        - If the engine is loading or copying them, do nothing. The completion
          frees them, or the server does at the transfer timeout.
        - If the client does not know the call, release it.
        """
        req_id = self._requests_by_call.get(call_id)
        if req_id is not None:
            commit = self._commits.get(req_id)
            if commit is not None and commit.submission.call_id == call_id:
                if commit.loaded:
                    # The engine already has the chunk ids and is loading them.
                    return
                logger.debug("Dropped commit %s at the server's request", req_id)
                self._forget_commit(req_id)
                self._reclaimed.add(req_id)
                self._session.notify(Release(call_id=call_id))
                return
            store = self._stores.get(req_id)
            if store is not None and store.submission.call_id == call_id:
                logger.debug("Dropped the store of %s at the server's request", req_id)
                self._forget_store(req_id)
                self._session.notify(Release(call_id=call_id))
                return
        if call_id in self._hands_out:
            # A worker may still be writing these chunks; its completion, or the
            # server's transfer timeout, frees them.
            logger.debug("Kept store %d: the engine is copying its chunks", call_id)
            return
        # A call the client gave up on, or already replaced: the server holds what
        # this client can no longer name.
        self._session.notify(Release(call_id=call_id))

    def _collect(self) -> None:
        """Put each reply that arrived on its submission. A missing reply,
        ``UnknownClient``, or ``Draining`` detaches the client."""
        for call_id, reply in self._session.take_replies().items():
            submission = self._submissions.pop(call_id, None)
            if reply is None or isinstance(reply, UnknownClient | Draining):
                what = "no reply" if reply is None else type(reply).__name__
                known = "" if submission is not None else ", which nothing waited on any more"
                self._detach(f"{what} to call {call_id}{known}")
                return
            if submission is not None:
                submission.reply = reply

    def _drop_commit(self, req_id: str) -> None:
        """Forget the request's commit, releasing the pins no load took."""
        commit = self._forget_commit(req_id)
        if commit is not None and commit.to_load:
            self._release(commit.submission.call_id, commit.submission.reply)

    def _drop_store(self, req_id: str) -> None:
        """Forget the request's pending store, releasing its reserved chunks."""
        store = self._forget_store(req_id)
        if store is not None:
            self._release(store.submission.call_id, store.submission.reply)

    def _forget_commit(self, req_id: str) -> _Commit | None:
        """Remove and return the request's commit, without releasing it."""
        commit = self._commits.pop(req_id, None)
        if commit is not None:
            self._requests_by_call.pop(commit.submission.call_id, None)
        return commit

    def _forget_store(self, req_id: str) -> _Store | None:
        """Remove and return the request's pending store, without releasing it."""
        store = self._stores.pop(req_id, None)
        if store is not None:
            self._requests_by_call.pop(store.submission.call_id, None)
        return store

    def _release(self, call_id: int, reply: FromServer | None) -> None:
        """Send ``Release`` for the call, unless its reply shows the server holds
        nothing for it. A reply that did not arrive may hide a reservation, so a
        missing one is released."""
        if reply is None or isinstance(reply, Committed | StoreSpec):
            self._session.notify(Release(call_id=call_id))

    def _detach(self, reason: str) -> None:
        """Detach, logging it once with ``reason``, and wait for a server to
        attach to again.

        Drops all state without releasing it, and sends no ``Leave``: the
        workers may still be copying into the chunks the engine holds, and
        ``Leave`` would free them at once. The server finds the old session gone
        and holds its records until the transfer timeout, or a restart keeps them
        as restored records. A ``Release`` queued just before the detach, such as
        a timed-out store's, still goes out."""
        self._submissions.clear()
        self._lookups.clear()
        self._commits.clear()
        self._stores.clear()
        self._requests_by_call.clear()
        self._reclaimed.clear()
        self._hands_out.clear()
        self._loading.clear()
        was_attached = self._attached
        self._attached = False
        if was_attached:
            logger.warning("Serving without the shared CPU pool: %s", reason)
        self._new_session()

    def _new_session(self) -> None:
        """Close the current session and open a fresh one to wait for a server.

        The old session's loss is sticky, and its replies, reclaims and monitor
        belong to a server that is gone. A fresh session also gets a new routing
        id, so a server that still holds the old connection as half-open accepts
        the new one.

        The old session sends no ``Leave`` (see ``_detach``), and closes within
        ``DETACH_FLUSH_MS``, which lets a queued ``Release`` reach a live server.
        The next attempt comes ``REATTACH_INTERVAL_S`` later."""
        self._must_leave = False
        self._session.close(linger_ms=DETACH_FLUSH_MS)
        self.session_id = secrets.token_hex(8)
        self._session = Session(self.address, self.session_id.encode())
        self._reattach_call_id = None
        self._waiting = True
        self._reattach_not_before = time.monotonic() + REATTACH_INTERVAL_S


def warn_without_pool(reason: str) -> None:
    """Log that the engine serves without the pool, and why."""
    logger.warning("Serving without the shared CPU pool: %s", reason)


def _defer_all(keys: list[OffloadKey]) -> StorePlan:
    """A plan that stores nothing now, and has the engine offer every key again."""
    return StorePlan(keys_to_store=[], chunk_ids=[], keys_to_retry=keys)
