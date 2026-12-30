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

"""The pool's snapshot: a snapshot through msgpack and back restores a pool that
answers and evicts like the original, for LRU and ARC, and an inconsistent
snapshot is refused."""

from collections import OrderedDict
from time import monotonic

import msgspec
import pytest
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus

from kvpoold.api.v1 import ShmFileRegion
from kvpoold.server.pool import Pool
from kvpoold.server.snapshot import ARCState, ChunkEntry, Segment, Snapshot, SnapshotRefused

from .fake_engine import KV_BYTES_PER_CHUNK, key
from .invariants import check, stats

LEASE = 30.0
TIMEOUT = 300.0
NOW = 1000.0
NUM_CHUNKS = 4
NO_REQUEST = ReqContext(req_id="")

REGION = ShmFileRegion(
    region_id=b"r" * 16,
    num_chunks=NUM_CHUNKS,
    kv_bytes_per_chunk=KV_BYTES_PER_CHUNK,
    segments=[("kvpoold.mmap", 0, NUM_CHUNKS * KV_BYTES_PER_CHUNK)],
)
SEGMENTS = [Segment(path="kvpoold.mmap", offset=0, length=NUM_CHUNKS * KV_BYTES_PER_CHUNK, dev=1, ino=2)]


def make_pool(cache_policy: str, num_chunks: int = NUM_CHUNKS) -> Pool:
    return Pool(num_chunks, cache_policy, LEASE, TIMEOUT)


def from_snapshot(snapshot: Snapshot, now: float, cache_policy: str = "lru") -> Pool:
    return Pool.from_snapshot(
        snapshot, now, cache_policy=cache_policy, lease_seconds=LEASE, transfer_timeout_seconds=TIMEOUT
    )


def store(pool: Pool, client, req_id: str, ids: list[int], call_id: int) -> tuple[list[bytes], list[int]]:
    result = pool.prepare_store(
        client,
        req_id,
        [key(i) for i in ids],
        [16 * (i + 1) for i in ids],
        store_call_id=call_id,
        trigger="on_compute",
        now=NOW,
    )
    assert result is not None
    keys_to_store, chunk_ids, _ = result
    pool.complete_store(client, call_id, keys_to_store, success=True)
    return keys_to_store, chunk_ids


def commit(pool: Pool, client, req_id: str, ids: list[int], call_id: int) -> list[int] | None:
    return pool.commit_hits(client, req_id, [key(i) for i in ids], commit_call_id=call_id, now=NOW)


def load(pool: Pool, client, req_id: str, ids: list[int], commit_call_id: int) -> bool:
    return pool.prepare_load(
        client,
        req_id,
        [key(i) for i in ids],
        [16 * (i + 1) for i in ids],
        commit_call_id=commit_call_id,
        now=NOW,
    )


def through_msgpack(snapshot: Snapshot) -> Snapshot:
    return msgspec.msgpack.decode(msgspec.msgpack.encode(snapshot), type=Snapshot)


def filled_pool(cache_policy: str) -> Pool:
    """A pool with chunks, an eviction order, a pinned key and a write in flight.
    The write is a key the pool does not hold, so it fits without evicting."""
    pool = make_pool(cache_policy)
    a = pool.attach_client("engine-a")
    b = pool.attach_client("engine-b")
    store(pool, a, "r1", [0, 1], call_id=1)
    store(pool, a, "r2", [2, 3], call_id=2)
    pool.request_finished(a, "r1")
    pool.request_finished(a, "r2")
    # Another request's access changes the eviction order: 0 is the most recent.
    assert commit(pool, b, "r3", [0], call_id=10) is not None
    assert load(pool, b, "r3", [0], commit_call_id=10)
    pool.request_finished(b, "r3")
    pool.prepare_store(a, "r4", [key(4)], [80], store_call_id=4, trigger="on_compute", now=NOW)
    return pool


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_a_snapshot_through_msgpack_restores_the_same_answers_and_evictions(cache_policy):
    original = filled_pool(cache_policy)
    snapshot = original.to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    restored = from_snapshot(through_msgpack(snapshot), NOW + 10, cache_policy)
    check(restored)

    # The same lookups, in the same order, answer the same.
    a = original.clients["engine-a"]
    b = restored.clients.get("engine-a") or restored.attach_client("engine-a")
    for i in (0, 1, 2, 3):
        assert restored.lookup(b, "q", key(i)) == original.lookup(a, "q", key(i)), i

    # The same store evicts the same chunk, both from an evictable one.
    evicted_original = original.prepare_store(a, "s1", [key(9)], [160], store_call_id=20, trigger="on_compute", now=NOW)
    evicted_restored = restored.prepare_store(b, "s1", [key(9)], [160], store_call_id=20, trigger="on_compute", now=NOW)
    assert evicted_restored is not None and evicted_original is not None
    assert evicted_restored[1] == evicted_original[1]
    assert [original.lookup(a, "q", key(i)) for i in (0, 1, 2, 3)] == [
        restored.lookup(b, "q", key(i)) for i in (0, 1, 2, 3)
    ]
    check(restored)


def test_a_snapshot_keeps_the_pins_and_writes_as_a_departed_client():
    pool = filled_pool("lru")
    snapshot = pool.to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    by_key = {chunk.key: chunk for chunk in snapshot.chunks}
    assert by_key[key(0)].ref_cnt == 1
    assert by_key[key(4)].ref_cnt == -1

    restored = from_snapshot(through_msgpack(snapshot), NOW + 10)
    [departed] = restored.departed
    assert departed.client_id == "<restored>"
    assert set(departed.writes) == {key(4)}
    assert all(call_id < 0 for call_id in [*departed.loads, *departed.stores])
    assert all(
        lease.expires_at == NOW + 10 + TIMEOUT for lease in [*departed.loads.values(), *departed.stores.values()]
    )
    assert stats(restored, restored.attach_client("engine-c"))["num_pinned_chunks"] == 1

    restored.sweep(NOW + 10 + TIMEOUT)
    check(restored)
    assert restored.departed == []
    assert stats(restored, restored.attach_client("engine-c"))["num_write_pending_chunks"] == 0


def test_restored_pins_are_one_load_per_layer_and_writes_one_store():
    """A key pinned twice is in both layers; a key pinned once only in the first;
    every write is in one store. The records stay a handful, not one per key."""
    pool = make_pool("lru")
    a = pool.attach_client("engine-a")
    store(pool, a, "r1", [0, 1, 2], call_id=1)
    pool.request_finished(a, "r1")
    assert commit(pool, a, "r2", [0, 1], call_id=2) is not None
    assert commit(pool, a, "r3", [0], call_id=3) is not None
    pool.prepare_store(a, "r4", [key(7)], [112], store_call_id=4, trigger="on_compute", now=NOW)
    pool.prepare_store(a, "r5", [key(8)], [128], store_call_id=5, trigger="on_compute", now=NOW)
    snapshot = pool.to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    by_key = {chunk.key: chunk for chunk in snapshot.chunks}
    assert (by_key[key(0)].ref_cnt, by_key[key(1)].ref_cnt) == (2, 1)

    restored = from_snapshot(through_msgpack(snapshot), NOW)
    check(restored)
    [departed] = restored.departed
    assert len(departed.loads) == 2, "one load per pin layer"
    assert sorted(sorted(load.keys) for load in departed.loads.values()) == [[key(0)], [key(0), key(1)]]
    assert len(departed.stores) == 1, "one store for every write"
    assert set(next(iter(departed.stores.values())).keys) == {key(7), key(8)}
    assert restored.manager._policy.get(key(0)).ref_cnt == 2

    restored.sweep(NOW + TIMEOUT)
    check(restored)
    assert restored.departed == []
    assert stats(restored, restored.attach_client("engine-c"))["num_pinned_chunks"] == 0
    assert stats(restored, restored.attach_client("engine-c"))["num_write_pending_chunks"] == 0


def test_restored_records_expire_with_one_hold_summary():
    """The sweep logs a few lines for the restored records, not one per key."""
    pool = make_pool("lru")
    a = pool.attach_client("engine-a")
    store(pool, a, "r1", [0, 1, 2], call_id=1)
    pool.request_finished(a, "r1")
    for i in range(3):
        assert commit(pool, a, f"r{i}", [0, 1, 2], call_id=10 + i) is not None
    snapshot = pool.to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    restored = from_snapshot(snapshot, NOW)
    with pytest.MonkeyPatch.context() as mp:
        records: list[str] = []
        mp.setattr("kvpoold.server.pool.logger.warning", lambda msg, *args: records.append(msg % args))
        restored.sweep(NOW + TIMEOUT)
    assert len(records) == 3, records  # one per load layer
    assert all("<restored>" in line for line in records), records
    check(restored)


def test_an_arc_snapshot_keeps_the_ghost_lists_and_target():
    pool = filled_pool("arc")
    snapshot = pool.to_snapshot(REGION, SEGMENTS)
    assert isinstance(snapshot, Snapshot) and isinstance(snapshot.arc, ARCState)
    restored = from_snapshot(through_msgpack(snapshot), NOW, "arc")
    policy = restored.manager._policy
    assert policy.target_t1_size == snapshot.arc.target_t1_size
    assert list(policy.b1) == snapshot.arc.b1
    assert list(policy.b2) == snapshot.arc.b2
    check(restored)


def arc_with_ghosts() -> Snapshot:
    """An ARC snapshot with its ghost lists in use: a store evicts into b1, and a
    later store evicts the chunk it replaced."""
    pool = make_pool("arc")
    a = pool.attach_client("engine-a")
    store(pool, a, "r1", [0, 1, 2, 3], call_id=1)
    pool.request_finished(a, "r1")
    store(pool, a, "r2", [4], call_id=2)
    pool.request_finished(a, "r2")
    snapshot = pool.to_snapshot(REGION, SEGMENTS)
    assert isinstance(snapshot, Snapshot) and isinstance(snapshot.arc, ARCState)
    assert snapshot.arc.b1, "the eviction left a ghost"
    return snapshot


def test_an_arc_restore_stores_requests_and_evicts_afterwards():
    """vLLM's ARC moves keys to the end and pops the oldest ghost, which only an
    OrderedDict supports; the restored structures must be ordered dicts."""
    snapshot = arc_with_ghosts()
    restored = from_snapshot(through_msgpack(snapshot), NOW, "arc")
    policy = restored.manager._policy
    assert all(type(part) is OrderedDict for part in (policy.t1, policy.t2, policy.b1, policy.b2))
    client = restored.attach_client("engine-a")

    # A store into the full pool evicts and may pop a ghost; finishing the request
    # moves keys to the end; more stores evict what is left.
    for i in range(5, 5 + 2 * NUM_CHUNKS):
        store(restored, client, f"r{i}", [i], call_id=100 + i)
        restored.request_finished(client, f"r{i}")
        check(restored)

    # A store of a key in a ghost list hits it and adapts the target.
    ghost = next(iter(policy.b1 or policy.b2))
    ghost_id = int.from_bytes(ghost[:32], "big")
    store(restored, client, "rg", [ghost_id], call_id=999)
    restored.request_finished(client, "rg")
    check(restored)


def test_restored_chunks_start_their_times_now():
    """vLLM measures a chunk's lifetime from ready_time, and its time to first
    demand from it too; a restored chunk became readable now, not at boot."""
    snapshot = filled_pool("lru").to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    before = monotonic()
    restored = from_snapshot(snapshot, NOW)
    after = monotonic()
    chunk = restored.manager._policy.get(key(0))
    assert chunk is not None
    assert before <= chunk.ready_time <= after
    assert chunk.last_demand_time == chunk.ready_time


def test_lru_order_breaks_a_rank_tie_by_key():
    """LRU's eviction index orders by (rank, key), so a snapshot keeps that order
    when two keys share a rank."""
    pool = make_pool("lru")
    high, low = key(1), key(2)  # high sorts first by key
    policy = pool.manager._policy
    for i, k in enumerate((low, high)):
        chunk = ChunkStatus(i)
        chunk.ref_cnt = 0
        policy.insert(k, chunk, NO_REQUEST)
        policy._ranks[k] = (1, 0)  # the same rank
    pool.manager._num_allocated_chunks = 2
    snapshot = pool.to_snapshot(REGION, SEGMENTS)
    assert isinstance(snapshot, Snapshot) and snapshot.arc is None
    assert [chunk.key for chunk in snapshot.chunks] == [high, low]
    restored = from_snapshot(snapshot, NOW)
    assert sorted(restored.manager._policy.chunks, key=restored.manager._policy._ranks.__getitem__) == [high, low]


def test_a_policy_from_a_module_path_has_no_snapshot():
    pool = Pool(
        NUM_CHUNKS, "LRUCachePolicy", LEASE, TIMEOUT, cache_policy_module_path="vllm.v1.kv_offload.cpu.policies.lru"
    )
    assert pool.to_snapshot(REGION, SEGMENTS) is None


def test_a_policy_from_a_module_path_does_not_restore_a_snapshot():
    """Even one that names a built-in class: such a pool never saves a snapshot,
    so it must not take one either."""
    snapshot = filled_pool("lru").to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    with pytest.raises(SnapshotRefused, match="module path"):
        Pool.from_snapshot(
            snapshot,
            NOW,
            cache_policy="LRUCachePolicy",
            lease_seconds=LEASE,
            transfer_timeout_seconds=TIMEOUT,
            cache_policy_module_path="vllm.v1.kv_offload.cpu.policies.lru",
        )


def test_a_snapshot_does_not_restore_into_a_pool_of_another_policy():
    snapshot = filled_pool("lru").to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    with pytest.raises(SnapshotRefused):
        from_snapshot(snapshot, NOW, "arc")


def inconsistent_snapshots():
    snapshot = filled_pool("lru").to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    chunks = snapshot.chunks
    yield (
        "duplicate key",
        msgspec.structs.replace(
            snapshot, chunks=[*chunks[:-1], ChunkEntry(key=chunks[-2].key, chunk_id=chunks[-1].chunk_id, ref_cnt=0)]
        ),
    )
    yield (
        "chunk id out of range",
        msgspec.structs.replace(
            snapshot, chunks=[*chunks[:-1], ChunkEntry(key=chunks[-1].key, chunk_id=99, ref_cnt=0)]
        ),
    )
    yield (
        "duplicate chunk id",
        msgspec.structs.replace(
            snapshot, chunks=[*chunks[:-1], ChunkEntry(key=chunks[-1].key, chunk_id=chunks[0].chunk_id, ref_cnt=0)]
        ),
    )
    yield (
        "ref_cnt below -1",
        msgspec.structs.replace(
            snapshot, chunks=[*chunks[:-1], ChunkEntry(key=chunks[-1].key, chunk_id=chunks[-1].chunk_id, ref_cnt=-2)]
        ),
    )


@pytest.mark.parametrize(
    "name, snapshot", list(inconsistent_snapshots()), ids=lambda x: x if isinstance(x, str) else ""
)
def test_from_snapshot_refuses_an_inconsistent_snapshot(name, snapshot):
    with pytest.raises(SnapshotRefused):
        from_snapshot(snapshot, NOW)


def test_a_large_pin_count_restores_its_layers_in_time_with_the_total_pins():
    """Building the pin layers takes time with the total pin count: one chunk with
    many pins does not cost a pass over every chunk per layer."""
    snapshot = filled_pool("lru").to_snapshot(REGION, SEGMENTS)
    assert snapshot is not None
    first, *rest = snapshot.chunks
    # Only the first chunk is pinned; the others keep their writes and lose their pins.
    unpinned = [msgspec.structs.replace(chunk, ref_cnt=min(chunk.ref_cnt, 0)) for chunk in rest]
    pinned = msgspec.structs.replace(
        snapshot,
        chunks=[ChunkEntry(key=first.key, chunk_id=first.chunk_id, ref_cnt=3), *unpinned],
    )
    restored = from_snapshot(pinned, NOW)
    [holder] = restored.departed
    assert [sorted(load.keys) for load in holder.loads.values()] == [[first.key]] * 3
    assert restored.manager._policy.get(first.key).ref_cnt == 3
    check(restored)
