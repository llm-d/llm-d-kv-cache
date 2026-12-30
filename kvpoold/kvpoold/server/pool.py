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

"""The pool's chunks, shared by every engine, and what each engine holds on them.

The chunks are tracked by vLLM's own ``CPUOffloadingManager``, so allocation,
eviction and the cache policy are vLLM's. ``Pool`` adds a record of which engine
holds which pins and writes (see ``kvpoold.server.clients``):

- ``commit_hits`` pins the keys a request will load. ``prepare_load`` moves those
  pins to the load, and ``complete_load`` releases them.
- ``prepare_store`` reserves chunks for an engine to fill, and ``complete_store``
  makes them readable.
- ``release`` frees a call's commit or reservation when the engine no longer
  needs it.

Nothing is held forever. ``sweep`` asks an engine to release a commit or
reservation once its lease ends, and frees anything still held after
``transfer_timeout_seconds``.
"""

import logging
from collections.abc import Iterable, Sequence
from itertools import chain
from time import monotonic
from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

from kvpoold.api.v1 import OffloadKey
from kvpoold.api.v1 import StoreTrigger as APIStoreTrigger
from kvpoold.server.clients import ClientContext, Commit, Load, Store

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import OffloadingConnectorStats

logger = logging.getLogger(__name__)

_NO_REQUEST = ReqContext(req_id="")
"""Passed to manager calls that require a request context but do not use it."""

_STORE_TRIGGERS: dict[APIStoreTrigger, StoreTrigger] = {
    "on_compute": StoreTrigger.ON_COMPUTE,
    "on_handoff": StoreTrigger.ON_HANDOFF,
}
"""The protocol's store triggers, mapped to vLLM's."""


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
        """Attached engines, by id."""
        self.departed: list[ClientContext] = []
        """Engines whose session ended without a ``Leave``. Their records are kept
        until the transfer timeout instead of being freed at once:

        - Writes: a worker may still be copying into the chunk. If the chunk were
          freed and reused, that copy would overwrite another engine's data.
        - Pins: the engine may still be running. If its chunks were freed and
          reused, it would load the wrong data.

        Departed engines are never sent a ``Reclaim``."""
        self.reclaims: list[tuple[str, int]] = []
        """``(client id, call id)`` for each ``Reclaim`` the last ``sweep`` started.
        The server sends them, since the pool has no sockets."""

    # --- Calls ----------------------------------------------------------------

    def lookup(self, client: ClientContext, req_id: str, key: OffloadKey) -> LookupResult:
        """vLLM's lookup. Pins nothing."""
        return self.manager.lookup(key, self._req_context(client, req_id))

    def commit_hits(
        self, client: ClientContext, req_id: str, keys: Sequence[OffloadKey], *, commit_call_id: int, now: float
    ) -> list[int] | None:
        """Pin the keys a request will load, and return their chunk ids in the order
        of ``keys``. Pins all of them or none: returns None if ``keys`` is empty or
        any key is not readable.

        The pins are recorded as a ``Commit`` under ``commit_call_id``. A pinned
        chunk keeps its chunk id, so the engine can load from these ids until the
        pins are released."""
        context = self._req_context(client, req_id)
        if not keys or any(self.manager.lookup(key, context) is not LookupResult.HIT for key in keys):
            return None
        # Pin without recording an access: only an actual load should count as a use.
        # Pin each key once, since the Commit records one pin per key.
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
        """Move the commit's pins on ``keys`` to a ``Load``, and record the load as a
        use of the keys. Returns False, changing nothing, if the commit is unknown
        or does not hold every key.

        The load keeps the pins until it completes, or until
        ``transfer_timeout_seconds`` have passed."""
        commit = client.commits.get(commit_call_id)
        wanted = set(keys)
        if commit is None or not wanted <= commit.keys:
            return False
        commit.keys -= wanted
        if not commit.keys:
            del client.commits[commit_call_id]
        # A commit is loaded at most once, so the load can share its call id.
        assert commit_call_id not in client.loads, f"commit {commit_call_id} is already being loaded"
        client.loads[commit_call_id] = Load(keys=wanted, expires_at=now + self.transfer_timeout_seconds)
        context = self._req_context(client, req_id, keys, positions)
        # Record the access that vLLM's prepare_load would; commit_hits skipped it.
        self.manager._record_request_cache_access(keys, context, reused_keys=keys)
        # Uses vLLM's clock, not the server's: on_demand compares this time with
        # chunk.ready_time, which vLLM sets from its own monotonic().
        self.manager.on_demand(keys, monotonic())
        return True

    def complete_load(self, client: ClientContext, call_id: int | None, keys: list[OffloadKey]) -> None:
        """Release the pins of the call's load on ``keys``. If the load is gone (for
        example, it expired), nothing is released, so a late completion never
        releases another load's pins."""
        released = client.complete_load(call_id, keys) if call_id is not None else []
        if len(released) < len(keys):
            logger.warning(
                "Client %s completed %d keys of load %s that the server does not hold",
                client.client_id,
                len(keys) - len(released),
                call_id,
            )
        self._unpin(released)

    def release(self, client: ClientContext, call_id: int) -> None:
        """Release the call's commit pins and fail its unfinished writes. A load's
        pins are kept until the load completes. An unknown call changes nothing."""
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
        """Reserve chunks for the engine to fill. Returns the keys to store, their
        chunk ids, and the keys to offer again later. Returns None if the pool
        cannot make room.

        The reservation is recorded as a ``Store`` under ``store_call_id``. If not
        every key fits, vLLM reserves the lowest positions first and the rest are
        offered again in a later step."""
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

    def complete_store(self, client: ClientContext, call_id: int | None, keys: list[OffloadKey], success: bool) -> None:
        """Complete the call's writes on ``keys``, under the store's trigger. If the
        store is gone (for example, it expired), nothing is completed, so a late
        completion never completes another store's writes."""
        trigger, completed = client.complete_store(call_id, keys) if call_id is not None else (None, [])
        if len(completed) < len(keys):
            logger.warning(
                "Client %s completed %d keys of store %s that the server does not hold",
                client.client_id,
                len(keys) - len(completed),
                call_id,
            )
        if trigger is not None and completed:
            self.manager.complete_store(completed, _NO_REQUEST, trigger=trigger, success=success)

    def request_finished(self, client: ClientContext, req_id: str) -> None:
        positions = client.requests.pop(req_id, None)
        if positions is not None:
            self.manager.on_request_finished(ReqContext(req_id=req_id, _offload_key_positions=positions))

    def get_stats(self) -> "OffloadingConnectorStats | None":
        """vLLM's counters since the last call. Reading them resets them."""
        return self.manager.get_stats()

    def attach_client(self, client_id: str, session_id: str = "") -> ClientContext:
        """The engine's record, created on its first attach with ``session_id``."""
        client = self.clients.get(client_id)
        if client is None:
            client = self.clients[client_id] = ClientContext(client_id=client_id, session_id=session_id)
        return client

    def detach_client(self, client_id: str) -> None:
        """The engine sent ``Leave``: release everything it holds at once, since its
        copies are done. An unknown engine is ignored."""
        client = self.clients.pop(client_id, None)
        if client is None:
            return
        for req_id in list(client.requests):
            self.request_finished(client, req_id)
        # A key held by several loads or commits appears once for each of them.
        self._unpin([key for held in chain(client.loads.values(), client.commits.values()) for key in held.keys])
        for store in client.stores.values():
            self._fail_store(store)

    def disconnect_client(self, client_id: str, now: float) -> None:
        """Move an engine whose session ended without a ``Leave`` to ``departed``
        (see ``departed`` for why its records are kept). Called when its scheduler
        attaches again under the same id.

        Loads keep their own expiry. Commits and stores expire
        ``transfer_timeout_seconds`` from ``now``, since a copy may have started at
        any time up to now. An unknown engine is ignored."""
        client = self.clients.pop(client_id, None)
        if client is None:
            return
        for req_id in list(client.requests):
            self.request_finished(client, req_id)
        if client.is_empty:
            return
        client.expire_all_at(now + self.transfer_timeout_seconds)
        self.departed.append(client)
        logger.warning(
            "Client %s departed with %d loads, %d commits and %d stores in flight; they are freed in %.0f s",
            client_id,
            len(client.loads),
            len(client.commits),
            len(client.stores),
            self.transfer_timeout_seconds,
        )

    # --- Leases ---------------------------------------------------------------

    def sweep(self, now: float) -> None:
        """Start a ``Reclaim`` for each attached engine's commit or store whose lease
        has ended (see ``reclaims``), and release everything that has expired, for
        attached and departed engines."""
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
        """Release the engine's expired commits and loads, and fail its expired
        stores."""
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
        for call_id, load in client.take_expired_loads(now):
            logger.warning(
                "Client %s never completed load %d; releasing %d pins", client.client_id, call_id, len(load.keys)
            )
            self._unpin(load.keys)

    # --- Pins and writes ------------------------------------------------------

    def _req_context(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[bytes] = (),
        positions: Sequence[int | None] = (),
    ) -> ReqContext:
        """A vLLM request context for one manager call, carrying every key position
        the engine has sent for the request, including ``positions`` for ``keys``."""
        known = client.requests.setdefault(req_id, {})
        for key, position in zip(keys, positions, strict=True):
            if position is not None:
                known[key] = position
        return ReqContext(req_id=req_id, _offload_key_positions=known)

    def _unpin(self, keys: Iterable[bytes]) -> None:
        """Release one pin per entry in ``keys``. The caller has already removed them
        from its records."""
        released = list(keys)
        if released:
            self.manager.complete_load(released, _NO_REQUEST)

    def _fail_store(self, store: Store) -> None:
        """Fail the store's unfinished writes in vLLM. The caller has already removed
        the store from its records."""
        self.manager.complete_store(list(store.keys), _NO_REQUEST, trigger=store.trigger, success=False)
