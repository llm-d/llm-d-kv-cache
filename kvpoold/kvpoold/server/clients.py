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

"""What the KVPoold server records for each engine.

An engine holds two kinds of things on the pool's chunks:

- **Pins.** A pin adds one to a chunk's ``ref_cnt`` in vLLM, so the chunk is not
  evicted. A ``CommitHits`` pins the keys a request will load (a ``Commit``).
  When the load starts, those pins move to a ``Load``, which keeps them until the
  load completes.
- **Writes.** A ``PrepareStore`` reserves chunks for the engine to fill (a
  ``Store``). Each reserved key has ``ref_cnt`` -1 until its copy completes.

Every record is kept under the call id that created it, because ``Release``,
``Reclaim`` and completions all name calls.
"""

from dataclasses import dataclass, field
from itertools import chain

from vllm.v1.kv_offload.base import StoreTrigger


@dataclass
class Commit:
    """The pins of one ``CommitHits`` that no load has taken yet."""

    keys: set[bytes]
    """The pinned keys, one pin each."""
    lease_ends_at: float
    """When the server sends ``Reclaim`` for these pins."""
    expires_at: float | None = None
    """When the server releases the pins itself. None until a ``Reclaim`` is sent
    or the engine departs."""


@dataclass
class Load:
    """The pins of a load in progress, taken over from its commit."""

    keys: set[bytes]
    """The keys still being copied, one pin each."""
    expires_at: float
    """When the server releases the pins itself, if the load never completes."""


@dataclass
class Store:
    """The chunks one ``PrepareStore`` reserved and the engine has not filled yet."""

    keys: set[bytes]
    """The reserved keys, one chunk each."""
    trigger: StoreTrigger
    """Why the engine stores them. vLLM's manager is told when they complete."""
    lease_ends_at: float
    """When the server sends ``Reclaim`` for this reservation."""
    expires_at: float | None = None
    """When the server fails the writes itself. None until a ``Reclaim`` is sent or
    the engine departs."""


@dataclass
class ClientContext:
    """Everything the server records for one engine."""

    client_id: str
    """The engine's id."""
    session_id: str = ""
    """The scheduler's session, which is also its connection's routing id."""
    probes_missed: int = 0
    """Probes in a row that found the scheduler's connection gone."""
    commits: dict[int, Commit] = field(default_factory=dict)
    """Commits by call id."""
    loads: dict[int, Load] = field(default_factory=dict)
    """Loads in progress, by the call id of the commit they load from."""
    stores: dict[int, Store] = field(default_factory=dict)
    """Reservations by call id."""
    writes: dict[bytes, int] = field(default_factory=dict)
    """Each reserved key, to the call id of its ``Store``. The same relation as
    ``stores``, looked up by key."""
    requests: dict[str, dict[bytes, int]] = field(default_factory=dict)
    """Each request's key positions, which vLLM's cache policy uses for ordering."""

    @property
    def is_empty(self) -> bool:
        """Whether the engine holds no pins and no writes."""
        return not (self.commits or self.stores or self.loads)

    def start_reclaims(self, now: float, expires_at: float) -> list[int]:
        """Mark each commit and store whose lease has ended, and return their call
        ids. The caller sends a ``Reclaim`` for each. If the engine does not answer,
        the record expires at ``expires_at``."""
        reclaims: list[int] = []
        for call_id, lease in chain(self.commits.items(), self.stores.items()):
            if lease.expires_at is None and lease.lease_ends_at <= now:
                lease.expires_at = expires_at
                reclaims.append(call_id)
        return reclaims

    def expire_all_at(self, expires_at: float) -> None:
        """Make every commit and store expire at ``expires_at``. Loads keep their own
        expiry."""
        for lease in chain(self.commits.values(), self.stores.values()):
            lease.expires_at = expires_at

    def expired_leases(self, now: float) -> list[tuple[int, Commit | Store]]:
        """The commits and stores that have expired, with their call ids."""
        return [
            (call_id, lease)
            for records in (self.commits, self.stores)
            for call_id, lease in records.items()
            if lease.expires_at is not None and lease.expires_at <= now
        ]

    def release(self, call_id: int) -> tuple[Commit | None, Store | None]:
        """Remove the call's commit and store, and return them. The caller releases
        their pins and fails their writes. Loads are not touched: a copy may still
        be reading them."""
        commit = self.commits.pop(call_id, None)
        store = self.stores.pop(call_id, None)
        if store is not None:
            for key in store.keys:
                del self.writes[key]
        return commit, store

    def complete_load(self, call_id: int, keys: list[bytes]) -> list[bytes]:
        """Remove ``keys`` from the call's load, and return the ones it held, for the
        caller to unpin. Returns nothing if the load is gone (for example, it
        expired), so a late completion never touches another load's pins."""
        load = self.loads.get(call_id)
        if load is None:
            return []
        completed = [key for key in keys if key in load.keys]
        load.keys.difference_update(completed)
        if not load.keys:
            del self.loads[call_id]
        return completed

    def complete_store(self, call_id: int, keys: list[bytes]) -> tuple[StoreTrigger | None, list[bytes]]:
        """Remove ``keys`` from the call's store, and return its trigger and the keys
        it held, for the caller to complete. Returns nothing if the store is gone
        (for example, it expired), so a late completion never completes another
        store's writes."""
        store = self.stores.get(call_id)
        if store is None:
            return None, []
        completed = [key for key in keys if key in store.keys]
        store.keys.difference_update(completed)
        for key in completed:
            del self.writes[key]
        if not store.keys:
            del self.stores[call_id]
        return store.trigger, completed

    def take_expired_loads(self, now: float) -> list[tuple[int, Load]]:
        """Remove the loads that have expired, and return them with their call ids,
        for the caller to unpin."""
        expired = [(call_id, load) for call_id, load in self.loads.items() if load.expires_at <= now]
        for call_id, _ in expired:
            del self.loads[call_id]
        return expired
