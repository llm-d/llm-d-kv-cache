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

"""The pool server's state for each engine attached to it.

A client holds pins and writes on the pool's chunks:

- A pin is one unit of a key's ``ref_cnt``. A commit's pins are granted by
  ``CommitHits``, and are held, released, reclaimed and expired together, by the
  call that granted them: ``ClientContext.commits`` keeps them by call id. A
  load's pins are the copies reading the chunk, and need only a count: any load
  pin on a key stands for any other, so ``ClientContext.loads`` keeps them by key,
  one expiry time each. ``CompletedTransfer`` names keys, not calls, which is why
  a load needs no call id.
- A store's reservation is a key with ``ref_cnt`` -1 that the client fills, from
  ``PrepareStore`` until ``CompleteStore``. Like a commit it belongs to the call
  that reserved it, so ``ClientContext.stores`` keeps the reservation by call id,
  and ``ClientContext.writes`` names the call filling each key.

A commit and a store are held for ``lease_seconds``, and then reclaimed; a load's
pins are held until ``transfer_timeout_seconds`` have passed, since a copy may
still be reading the chunk. A client whose connection is lost keeps its context,
in ``kvpoold.server.pool.Pool.departed``, until the server has freed everything
in it.
"""

from collections import deque
from dataclasses import dataclass, field
from itertools import chain

from vllm.v1.kv_offload.base import StoreTrigger


@dataclass
class Commit:
    """One ``CommitHits``'s pins that no load took, by the call that granted them."""

    keys: set[bytes]
    """One pin on each key."""
    lease_ends_at: float
    """When the server asks the client for the pins with ``Reclaim``."""
    expires_at: float | None = None
    """When the server frees the pins on its own, or None while it does not: set
    when ``Reclaim`` is sent, or when the client departs."""


@dataclass
class Store:
    """One ``PrepareStore``'s reservation: the chunks the client fills on its behalf."""

    keys: set[bytes]
    """The keys reserved, one chunk each."""
    trigger: StoreTrigger
    """Why the engine stores them, which the manager is told when one completes."""
    lease_ends_at: float
    """When the server asks the client for the reservation with ``Reclaim``."""
    expires_at: float | None = None
    """When the server fails the writes on its own, or None while it does not: set
    when ``Reclaim`` is sent, or when the client departs."""


@dataclass
class ClientContext:
    """One engine, from its first accepted attach."""

    client_id: str
    """Engine id."""
    commits: dict[int, Commit] = field(default_factory=dict)
    """Each commit not yet loaded, by the call id of its ``CommitHits``."""
    stores: dict[int, Store] = field(default_factory=dict)
    """Each incomplete store reservation, by the call id of its ``PrepareStore``."""
    writes: dict[bytes, int] = field(default_factory=dict)
    """Each key with ref_cnt -1 the client fills, to the ``PrepareStore`` call id
    that reserved it."""
    loads: dict[bytes, deque[float]] = field(default_factory=dict)
    """Key to the expiry time of each load pin on it, oldest first: the time the
    load started plus ``transfer_timeout_seconds``."""
    requests: dict[str, dict[bytes, int]] = field(default_factory=dict)
    """Request id to the end-token position of each of its keys that the engine
    sent, for the cache policy's ordering. The manager keeps the rest of the
    request's state by its id."""

    @property
    def is_empty(self) -> bool:
        """Whether the client holds no commit, no store and no load pin."""
        return not (self.commits or self.stores or self.loads)

    def start_reclaims(self, now: float, expires_at: float) -> list[int]:
        """Mark each commit and reservation whose lease ended for reclaim, to be freed
        at ``expires_at`` if the client does not answer.

        Return their call ids. The caller sends the ``Reclaim`` messages.
        """
        reclaims: list[int] = []
        for call_id, lease in chain(self.commits.items(), self.stores.items()):
            if lease.expires_at is None and lease.lease_ends_at <= now:
                lease.expires_at = expires_at
                reclaims.append(call_id)
        return reclaims

    def expire_all_at(self, expires_at: float) -> None:
        """Schedule every commit and reservation to be freed at ``expires_at``, replacing
        any time a ``Reclaim`` set. Load pins keep their own expiry."""
        for lease in chain(self.commits.values(), self.stores.values()):
            lease.expires_at = expires_at

    def expired_leases(self, now: float) -> list[tuple[int, Commit | Store]]:
        """Return the call id and record of each commit and store whose ``expires_at``
        has passed."""
        return [
            (call_id, lease)
            for records in (self.commits, self.stores)
            for call_id, lease in records.items()
            if lease.expires_at is not None and lease.expires_at <= now
        ]

    def release(self, call_id: int) -> tuple[Commit | None, Store | None]:
        """Remove and return the commit and store of call ``call_id``, and drop the
        store's keys from ``writes``. Return ``(None, None)`` when the call holds
        neither. The caller releases the commit's pins and fails the store.
        """
        commit = self.commits.pop(call_id, None)
        store = self.stores.pop(call_id, None)
        if store is not None:
            for key in store.keys:
                del self.writes[key]
        return commit, store

    def take_expired_loads(self, now: float) -> list[bytes]:
        """Remove the expired load pins and return one key per removed pin, for the
        caller to unpin.

        The expiry times are oldest first, so the walk stops at the first live one.
        """
        freed: list[bytes] = []
        for key, expiries in list(self.loads.items()):
            while expiries and expiries[0] <= now:
                expiries.popleft()
                freed.append(key)
            if not expiries:
                del self.loads[key]
        return freed
