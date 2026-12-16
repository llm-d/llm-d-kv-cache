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
        "client_pins": sum(client.pins.values()),
        "client_writes": len(client.writes),
    }


def check(pool: Pool) -> None:
    """Assert that the manager's counters and chunk pool, and the clients' pins
    and writes, are consistent with each other."""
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

    # A chunk's ref_cnt is the clients' pins on it, or -1 for a write.
    pins: dict[bytes, int] = {}
    writes: dict[bytes, int] = {}
    for client in pool.clients.values():
        for key, count in client.pins.items():
            assert count > 0, "a pin count of zero is deleted"
            pins[key] = pins.get(key, 0) + count
        for key in client.writes:
            writes[key] = writes.get(key, 0) + 1
        # Each commit's pins no load took are among the client's pins.
        committed: dict[bytes, int] = {}
        for commit in client.commits.values():
            assert +commit, "a commit whose pins every load took is deleted"
            for key, count in commit.items():
                committed[key] = committed.get(key, 0) + count
        for key, count in committed.items():
            assert count <= client.pins.get(key, 0), key
    for key, chunk in chunks.items():
        if chunk.ref_cnt == -1:
            assert writes.get(key) == 1 and key not in pins, key
        else:
            assert chunk.ref_cnt == pins.get(key, 0) and key not in writes, key
    assert set(pins) | set(writes) <= set(chunks)
