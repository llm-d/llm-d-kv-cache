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

"""Checks that the pool's bookkeeping agrees with vLLM's manager."""

from kvpoold.server.clients import ClientContext
from kvpoold.server.pool import Pool


def resident_chunks(pool: Pool) -> dict[bytes, object]:
    """Key to its chunk, for every chunk the cache policy holds."""
    policy = pool.manager._policy
    if hasattr(policy, "chunks"):  # LRU
        return dict(policy.chunks)
    return {**policy.t1, **policy.t2}  # ARC


def stats(pool: Pool, client: ClientContext) -> dict[str, int]:
    """The manager's chunk counters, the number of clients, and the client's pins and writes."""
    manager = pool.manager
    num_free = manager._get_num_free_chunks()
    num_evictable = manager._num_evictable_cache_chunks
    num_write_pending = manager._num_write_pending_chunks
    return {
        "num_chunks": manager._num_chunks,
        "num_free_chunks": num_free,
        "num_evictable_chunks": num_evictable,
        "num_write_pending_chunks": num_write_pending,
        "num_pinned_chunks": manager._num_chunks - num_free - num_evictable - num_write_pending,
        "num_clients": len(pool.clients),
        "client_pins": _pin_total(client),
        "client_writes": len(client.writes),
    }


def _pin_total(client: ClientContext) -> int:
    """Every pin the client holds: on its keys from loads, and from its commits."""
    return sum(len(expiries) for expiries in client.loads.values()) + sum(
        len(commit.keys) for commit in client.commits.values()
    )


def check(pool: Pool) -> None:
    """Assert that the manager's counters and chunk pool, and the clients' pins and
    writes, are consistent with each other.

    For each key, its ``ref_cnt`` is the sum over attached and departed clients of
    the key's load pins and of the commits holding it. A key with ``ref_cnt`` -1 is
    in exactly one client's writes, and in no pin record."""
    manager = pool.manager
    chunks = resident_chunks(pool)

    # Every chunk id is held by exactly one chunk, or is free.
    held = sorted(chunk.chunk_id for chunk in chunks.values())
    free = sorted(manager._free_list)
    assert sorted(held + free) == list(range(manager._num_allocated_chunks))
    assert manager._get_num_free_chunks() + len(chunks) == manager._num_chunks

    # The manager's counters match the chunks' states.
    assert manager._num_evictable_cache_chunks == sum(chunk.ref_cnt == 0 for chunk in chunks.values())
    assert manager._num_write_pending_chunks == sum(chunk.ref_cnt == -1 for chunk in chunks.values())

    pins: dict[bytes, int] = {}
    writes: dict[bytes, int] = {}
    for client in [*pool.clients.values(), *pool.departed]:
        for key, expiries in client.loads.items():
            assert expiries, "a key with no load pins is deleted"
            pins[key] = pins.get(key, 0) + len(expiries)
        for commit in client.commits.values():
            assert commit.keys, "a commit whose pins every load took is deleted"
            for key in commit.keys:
                pins[key] = pins.get(key, 0) + 1
        for key in client.writes:
            writes[key] = writes.get(key, 0) + 1
        # The two store records are one relation, read in each direction.
        assert client.writes == {key: call_id for call_id, store in client.stores.items() for key in store.keys}, (
            "each write names the store that holds its key"
        )
        assert all(store.keys for store in client.stores.values()), "a store with no writes left is deleted"
    for client in pool.departed:
        # The same id may be attached again, under a new context.
        assert all(client is not attached for attached in pool.clients.values()), "a departed client is not attached"
        assert all(lease.expires_at is not None for lease in [*client.commits.values(), *client.stores.values()]), (
            "everything a departed client holds is scheduled to be freed"
        )

    for key, chunk in chunks.items():
        if chunk.ref_cnt == -1:
            assert writes.get(key) == 1 and key not in pins, key
        else:
            assert chunk.ref_cnt == pins.get(key, 0) and key not in writes, key
    assert set(pins) | set(writes) <= set(chunks)
