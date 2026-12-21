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

"""The pool's records, shared by every engine, and each engine's pins and writes on them.

The records are vLLM's own ``CPUOffloadingManager`` over the region's chunks, so
chunk allocation, eviction and the cache policy are vLLM's. The manager sees
vLLM's keys as they are, which every engine shares. The records add who holds
what:

- A pin is one unit of a key's ``ref_cnt``, held by one client. ``lookup`` pins
  nothing. ``commit_hits`` pins every key a request will load, so no other
  client evicts them before this client loads them, and records them as one
  ``Commit`` under the commit's call id. ``prepare_load`` hands a commit's pins to
  the load, which holds them by key; ``complete_load`` releases a load's pins, and
  ``release`` frees the pins of a commit that no load took. The commit takes
  vLLM's ``prepare_load`` pin without recording the access, and returns the chunk
  ids the request will load, which the pin keeps. The load records the access and
  the demand, so only a commit the request loads is a use of the keys.
- A write is a key with ``ref_cnt`` -1 that one client fills, from
  ``prepare_store`` until ``complete_store``, or until ``release`` fails it.

A commit's pins and a write are held for ``lease_seconds``, and then reclaimed.
A load's pins are held until ``transfer_timeout_seconds`` have passed, since a
copy may still be reading the chunk. ``sweep`` reads those records and starts the
reclaims and frees; the server sends them. A client that leaves frees everything
at once, since its copies are done. ``disconnect_client`` moves a client whose
session ended without a ``Leave`` into ``departed``, where the sweep frees its
records on the transfer timeout: the server calls it when the client's scheduler
attaches again under the same id.

Each request a client calls about gets a vLLM ``ReqContext``, which carries the
request's state in the manager and the cache policy, and the positions of its
keys. ``request_finished`` hands it to the manager's ``on_request_finished``.
"""

import logging
from collections import deque
from collections.abc import Iterable, Sequence
from itertools import chain
from time import monotonic
from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

from kvpoold.api.v1 import OffloadKey
from kvpoold.api.v1 import StoreTrigger as APIStoreTrigger
from kvpoold.server.clients import ClientContext, Commit, Store

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import OffloadingConnectorStats

logger = logging.getLogger(__name__)

_NO_REQUEST = ReqContext(req_id="")
"""For the manager calls that take a request context and do not read it."""

_STORE_TRIGGERS: dict[APIStoreTrigger, StoreTrigger] = {
    "on_compute": StoreTrigger.ON_COMPUTE,
    "on_handoff": StoreTrigger.ON_HANDOFF,
}
"""Each trigger the protocol names, as vLLM's manager takes it."""


class Pool:
    def __init__(
        self,
        num_chunks: int,
        cache_policy: str = "lru",
        lease_seconds: float = 30.0,
        transfer_timeout_seconds: float = 300.0,
        *,
        cache_policy_module_path: str | None = None,
    ) -> None:
        self.lease_seconds = lease_seconds
        self.transfer_timeout_seconds = transfer_timeout_seconds
        self.manager = CPUOffloadingManager(
            num_chunks,
            cache_policy=cache_policy,
            cache_policy_module_path=cache_policy_module_path,
            enable_events=False,
        )
        self.clients: dict[str, ClientContext] = {}
        """Client id to its context."""
        self.departed: list[ClientContext] = []
        """The clients whose connection was lost, kept until the sweep has freed
        everything they held.

        They are not freed at once, for a different reason for each kind of record:

        - A write may still be filled by one of its workers, whose process can
          outlive the scheduler's connection. A chunk freed at once could be reserved
          by another client's store and then overwritten by that stale copy,
          corrupting the other client's data.
        - A pin only protects a chunk a copy reads, and a stale read harms no one
          else. But a lost connection does not prove the engine is dead: one that is
          still serving would load chunks freed and overwritten under it, and answer
          with wrong output. So pins are held too.

        A departed client is never sent a ``Reclaim``: it cannot answer one."""
        self.reclaims: list[tuple[str, int]] = []
        """The ``(client id, call id)`` of each ``Reclaim`` that the last ``sweep``
        decided to send. The pool records it here rather than sending it, since the
        pool holds no sockets; ``KVPooldServer.sweep_if_due`` reads this list after
        each sweep and sends the messages. Replaced on every sweep."""

    # --- Calls ----------------------------------------------------------------

    def lookup(self, client: ClientContext, req_id: str, key: OffloadKey) -> LookupResult:
        """vLLM's lookup. It pins nothing."""
        return self.manager.lookup(key, self._req_context(client, req_id))

    def commit_hits(
        self, client: ClientContext, req_id: str, keys: Sequence[OffloadKey], *, commit_call_id: int, now: float
    ) -> list[int] | None:
        """Pin every key of a request so it can be loaded, and return their chunk
        ids in the order of ``keys``.

        It pins all of them or none. It returns None, pinning nothing, when ``keys``
        is empty, or when any key is not readable.

        The pins are recorded as one ``Commit`` under ``commit_call_id``, which the
        load, the release and the reclaim name. A pinned chunk keeps its chunk id
        until the commit's pins are released, so the client can load from these ids
        until then. A commit the request never loads is not a use of the keys: only
        the load raises their recency."""
        context = self._req_context(client, req_id)
        if not keys or any(self.manager.lookup(key, context) is not LookupResult.HIT for key in keys):
            return None
        # The pin only: the commit is not the request's access. The load is, and
        # its ``prepare_load`` records it, so a commit the request never loads
        # does not raise the keys' recency.
        # One pin per distinct key, as the Commit records them: vLLM's _prepare_load
        # pins once per entry, so a repeated key would hold a pin no record frees.
        unique = list(dict.fromkeys(keys))
        spec = self.manager._prepare_load(unique, context, record_access=False)
        assert isinstance(spec, CPULoadStoreSpec)
        client.commits[commit_call_id] = Commit(keys=set(unique), lease_ends_at=now + self.lease_seconds)
        chunk_ids = dict(zip(unique, spec.chunk_ids.tolist(), strict=True))
        return [chunk_ids[key] for key in keys]

    def prepare_load(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
        *,
        commit_call_id: int,
        now: float,
    ) -> bool:
        """Hand the commit's pins on ``keys`` to the load, and record the load as a use
        of the keys: the cache policy's access and the peers' demand.

        Return True once the pins are handed over.
        Return False, changing nothing, when the commit is unknown, or does not
        hold every key.

        The copies hold the pins from now until their completion, or until
        ``transfer_timeout_seconds`` have passed."""
        commit = client.commits.get(commit_call_id)
        wanted = set(keys)
        if commit is None or not wanted <= commit.keys:
            return False
        commit.keys -= wanted
        # Release commit that handed off all its keys
        if not commit.keys:
            del client.commits[commit_call_id]
        # Add the keys to loads in the client context
        for key in wanted:
            client.loads.setdefault(key, deque()).append(now + self.transfer_timeout_seconds)
        context = self._req_context(client, req_id, keys, positions)
        # The access vLLM's prepare_load records for a load; the pins were taken at
        # commit time without it (record_access=False).
        self.manager._record_request_cache_access(keys, context, reused_keys=keys)
        # The demand vLLM's prepare_load marks for a load. It is in vLLM's clock, not
        # the server's: on_demand compares it with chunk.ready_time, which the manager
        # sets from its own monotonic().
        self.manager.on_demand(keys, monotonic())
        return True

    def complete_load(self, client: ClientContext, keys: Iterable[OffloadKey]) -> None:
        """vLLM's complete_load: each key's load pin is released.

        The completion names keys, not the calls that asked for them, so the oldest
        load pin on each key goes. The timeout is the same for every load, so expiry
        order is start order."""
        released: list[bytes] = []
        for key in keys:
            expiries = client.loads.get(key)
            if not expiries:
                logger.warning("%s completed a load of %r it holds no pin for", client.client_id, key)
                continue
            expiries.popleft()
            if not expiries:
                del client.loads[key]
            released.append(key)
        self._unpin(released)

    def release(self, client: ClientContext, call_id: int) -> None:
        """Free what the client's call ``call_id`` holds: the pins of its commit that
        no load took, or the writes of its store that are not completed, whose
        chunks are freed. A call the server holds nothing for, or that it released
        already, changes nothing. Pins and writes of the client's other calls are
        kept."""
        commit, store = client.release(call_id)
        if commit is not None:
            self._unpin(commit.keys)
        if store is not None:
            self._fail_store(store)

    def prepare_store(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
        *,
        store_call_id: int,
        trigger: APIStoreTrigger,
        now: float,
        drain: bool = False,
    ) -> tuple[list[OffloadKey], list[int], list[OffloadKey]] | None:
        """vLLM's prepare_store: the keys to store, which become the client's
        writes, their chunk ids, and the keys to offer again. None when the pool
        cannot evict enough.

        The writes are recorded under ``store_call_id``, the ``PrepareStore``'s call
        id, which ``release`` names to free the ones ``complete_store`` did not take,
        and which ``Reclaim`` names once the reservation's lease ends.

        ``trigger`` is why the engine stores the keys, which the manager is told.

        When the offer does not fit, vLLM stores the keys that do, lowest
        positions first, and evicts every other evictable chunk to make room. The
        rest are the keys to offer again, which the engine offers in a later step."""
        context = self._req_context(client, req_id, keys, positions)
        output = self.manager.prepare_store(keys, context, trigger=_STORE_TRIGGERS[trigger], drain=drain)
        if output is None:
            return None
        stored = list(output.keys_to_store)
        if stored:
            client.stores[store_call_id] = Store(
                keys=set(stored), trigger=_STORE_TRIGGERS[trigger], lease_ends_at=now + self.lease_seconds
            )
            for key in stored:
                client.writes[key] = store_call_id
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        return stored, output.store_spec.chunk_ids.tolist(), list(output.keys_to_retry)

    def complete_store(self, client: ClientContext, keys: Sequence[OffloadKey], success: bool) -> None:
        """vLLM's complete_store, for the keys among the client's writes. Each key's
        store completes under the trigger it was reserved with."""
        completed: dict[int, list[OffloadKey]] = {}
        for key in keys:
            call_id = client.writes.pop(key, None)
            if call_id is not None:
                completed.setdefault(call_id, []).append(key)
        for call_id, completed_keys in completed.items():
            reservation = client.stores[call_id]
            reservation.keys -= set(completed_keys)
            if not reservation.keys:
                del client.stores[call_id]
            self.manager.complete_store(completed_keys, _NO_REQUEST, trigger=reservation.trigger, success=success)

    def request_finished(self, client: ClientContext, req_id: str) -> None:
        positions = client.requests.pop(req_id, None)
        if positions is not None:
            self.manager.on_request_finished(ReqContext(req_id=req_id, _offload_key_positions=positions))

    def get_stats(self) -> "OffloadingConnectorStats | None":
        """vLLM's get_stats: the pool's counters since the last call. The manager
        resets the counters it reports, so a caller that does not read them lets
        them grow."""
        return self.manager.get_stats()

    def attach_client(self, client_id: str) -> ClientContext:
        """The client's context, made on its first accepted attach and kept after
        it as long as the client is attached."""
        client = self.clients.get(client_id)
        if client is None:
            client = self.clients[client_id] = ClientContext(client_id=client_id)
        return client

    def detach_client(self, client_id: str) -> None:
        """The client left: free everything it holds at once. Its copies are done,
        so nothing of it moves to ``departed``. A client that is not attached has
        nothing to release, so detaching it is a no-op."""
        client = self.clients.pop(client_id, None)
        if client is None:
            return
        for req_id in list(client.requests):
            self.request_finished(client, req_id)
        # One entry per pin, since vLLM's complete_load drops one ref_cnt per key named:
        # a key with n load pins appears n times.
        load_pins = [key for key, expiries in client.loads.items() for _ in expiries]
        commit_pins = [key for commit in client.commits.values() for key in commit.keys]
        self._unpin(load_pins + commit_pins)
        for store in client.stores.values():
            self._fail_store(store)

    def disconnect_client(self, client_id: str, now: float) -> None:
        """Move a client whose session ended without a ``Leave`` to ``departed``
        instead of freeing what it holds (see ``departed`` for why). The server calls
        it when the client's scheduler attaches again under the same id.

        Load pins keep their own expiry. Commit pins and writes are freed
        ``transfer_timeout_seconds`` after ``now``, since a copy of one could have
        started at any time up to it. A client that is not attached is ignored.
        """
        client = self.clients.pop(client_id, None)
        if client is None:
            return
        # Its requests end with it: the manager's state for them is not kept.
        for req_id in list(client.requests):
            self.request_finished(client, req_id)
        if client.is_empty:
            return
        client.expire_all_at(now + self.transfer_timeout_seconds)
        self.departed.append(client)
        logger.warning(
            "Client %s departed with %d loads, %d commits and %d stores in flight; they are freed in %.0f s",
            client_id,
            sum(len(expiries) for expiries in client.loads.values()),
            len(client.commits),
            len(client.stores),
            self.transfer_timeout_seconds,
        )

    # --- Leases ---------------------------------------------------------------

    def sweep(self, now: float) -> None:
        """Start a reclaim for every attached client's commit and reservation whose
        lease ended, and release what has expired, for attached and departed clients
        alike. Each release is logged as it is made.

        The ``Reclaim`` messages to send are in ``self.reclaims``."""
        expires_at = now + self.transfer_timeout_seconds
        self.reclaims = [
            (client.client_id, call_id)
            for client in self.clients.values()
            for call_id in client.start_reclaims(now, expires_at)
        ]
        for client in chain(self.clients.values(), self.departed):
            self._expire(client, now)
        self.departed = [client for client in self.departed if not client.is_empty]

    def _expire(self, client: ClientContext, now: float) -> None:
        """Release the client's commits and load pins, and fail its stores, whose
        expiry has passed."""
        for call_id, lease in client.expired_leases(now):
            if isinstance(lease, Commit):
                logger.warning(
                    "Client %s did not release commit %d in time; releasing %d pins",
                    client.client_id,
                    call_id,
                    len(lease.keys),
                )
            else:
                logger.warning(
                    "Client %s did not complete store %d in time; failing %d writes",
                    client.client_id,
                    call_id,
                    len(lease.keys),
                )
            self.release(client, call_id)
        expired_loads = client.take_expired_loads(now)
        if expired_loads:
            logger.warning(
                "Client %s never completed %d loads; releasing their pins", client.client_id, len(expired_loads)
            )
        self._unpin(expired_loads)

    # --- Pins and writes ------------------------------------------------------

    def _req_context(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[bytes] = (),
        positions: Sequence[int | None] = (),
    ) -> ReqContext:
        """A context for one manager call about the request, with the given keys'
        positions recorded first. vLLM's context is made per call, and the manager
        keeps the request's state by its id, so the client keeps the request's
        positions and every call's context carries them."""
        known = client.requests.setdefault(req_id, {})
        for key, position in zip(keys, positions, strict=True):
            if position is not None:
                known[key] = position
        return ReqContext(req_id=req_id, _offload_key_positions=known)

    def _unpin(self, keys: Iterable[bytes]) -> None:
        """Release one pin on each of ``keys``, in one call to the manager. The caller
        has already removed the pins from the client's commits or loads."""
        released = list(keys)
        if released:
            # vLLM's complete_load releases one unit of ref_cnt per key it is given.
            self.manager.complete_load(released, _NO_REQUEST)

    def _fail_store(self, store: Store) -> None:
        """Fail the writes ``store`` has not completed, under the trigger it was
        reserved with. The caller has already removed the store from the client."""
        self.manager.complete_store(list(store.keys), _NO_REQUEST, trigger=store.trigger, success=False)
