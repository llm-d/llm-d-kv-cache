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

"""The records: vLLM's CPUOffloadingManager shared by several clients, and the
clients' pins and writes on it."""

from collections import Counter

import pytest
from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

from kvpoold.server.clients import ClientContext
from kvpoold.server.pool import Pool

from .fake_engine import key
from .invariants import check, stats


def position(i: int) -> int:
    return 16 * (i + 1)


def make_pool(num_chunks: int = 4, cache_policy: str = "lru") -> Pool:
    return Pool(num_chunks, cache_policy)


def add_client(pool: Pool, client_id: str) -> ClientContext:
    return pool.attach_client(client_id)


def store(pool: Pool, client: ClientContext, req_id: str, ids: list[int]):
    """Store the keys and complete the store; return the keys stored, their chunk
    ids and the keys to offer again."""
    result = pool.prepare_store(client, req_id, [key(i) for i in ids], [position(i) for i in ids])
    assert result is not None
    pool.complete_store(client, result[0], success=True)
    return result


def lookup(pool: Pool, client: ClientContext, req_id: str, i: int) -> LookupResult:
    return pool.lookup(client, req_id, key(i))


def commit(pool: Pool, client: ClientContext, req_id: str, *ids: int) -> list[int] | None:
    return pool.commit_hits(client, req_id, [key(i) for i in ids])


@pytest.fixture
def pool() -> Pool:
    return make_pool()


@pytest.fixture
def a(pool) -> ClientContext:
    return add_client(pool, "engine-a")


@pytest.fixture
def b(pool) -> ClientContext:
    return add_client(pool, "engine-b")


# --- Pins ---------------------------------------------------------------------


def test_a_lookup_pins_nothing(pool, a):
    store(pool, a, "r1", [0])
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    assert lookup(pool, a, "r2", 1) is LookupResult.MISS
    assert pool.prepare_store(a, "r1", [key(2)], [position(2)]) is not None
    assert lookup(pool, a, "r3", 2) is LookupResult.HIT_PENDING
    assert a.pins == {}
    assert stats(pool, a)["num_pinned_chunks"] == 0
    check(pool)


def test_a_commit_pins_every_key_for_the_client(pool, a):
    store(pool, a, "r1", [0, 1])
    assert commit(pool, a, "r2", 0, 1)
    assert a.pins == {key(0): 1, key(1): 1}
    assert stats(pool, a)["num_pinned_chunks"] == 2
    check(pool)


@pytest.mark.parametrize("unreadable", ["missing", "pending"])
def test_a_commit_with_a_key_that_is_not_readable_pins_nothing(pool, a, unreadable):
    store(pool, a, "r1", [0])
    if unreadable == "pending":
        assert pool.prepare_store(a, "r1", [key(1)], [position(1)]) is not None
    assert not commit(pool, a, "r2", 0, 1)
    assert a.pins == {}
    assert stats(pool, a)["num_pinned_chunks"] == 0
    check(pool)


def test_an_empty_commit_pins_nothing(pool, a):
    assert not commit(pool, a, "r1")
    check(pool)


def test_the_commit_pin_carries_the_load_until_complete_load(pool, a):
    _, chunk_ids, _ = store(pool, a, "r1", [0, 1])
    assert commit(pool, a, "r2", 0, 1) == chunk_ids
    assert pool.prepare_load(a, "r2", [key(0), key(1)], [position(0), position(1)])
    assert a.pins == {key(0): 1, key(1): 1}
    assert stats(pool, a)["num_pinned_chunks"] == 2
    check(pool)

    pool.complete_load(a, [key(0), key(1)])
    assert a.pins == {}
    assert stats(pool, a)["num_evictable_chunks"] == 2
    check(pool)


def test_a_load_keeps_another_clients_pin(pool, a, b):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    commit(pool, b, "r3", 0)
    pool.prepare_load(a, "r2", [key(0)], [position(0)])
    assert (a.pins, b.pins) == ({key(0): 1}, {key(0): 1})
    check(pool)

    pool.complete_load(a, [key(0)])
    assert stats(pool, a)["num_pinned_chunks"] == 1
    check(pool)


def test_a_load_needs_a_commit_pin_for_each_time_it_names_a_key(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    assert not pool.prepare_load(a, "r2", [key(0), key(0)], [position(0), position(0)])
    assert a.pins == {key(0): 1}
    check(pool)


def test_a_load_of_a_key_the_client_has_not_pinned_is_refused(pool, a, b):
    store(pool, a, "r1", [0])
    lookup(pool, a, "r2", 0)  # a lookup is not a commit
    assert not pool.prepare_load(a, "r2", [key(0)], [position(0)])
    # Another client's pin on the key is not this client's.
    commit(pool, b, "r3", 0)
    assert not pool.prepare_load(a, "r2", [key(0)], [position(0)])
    check(pool)


def test_release_hits_releases_that_many_pins(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    commit(pool, a, "r3", 0)
    assert a.pins[key(0)] == 2

    pool.release_hits(a, [(key(0), 1)])
    assert a.pins[key(0)] == 1
    check(pool)

    # Releasing more than the client holds releases what it holds.
    pool.release_hits(a, [(key(0), 5)])
    assert a.pins == {}
    check(pool)


def test_a_pin_is_held_until_the_client_releases_it(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    store(pool, a, "r3", [1, 2, 3])
    assert pool.prepare_store(a, "r4", [key(4)], [position(4)]) is not None  # evicts 1, 2 or 3
    assert lookup(pool, a, "r5", 0) is LookupResult.HIT
    check(pool)


# --- Writes -------------------------------------------------------------------


def test_a_successful_store_makes_its_keys_evictable(pool, a):
    result = pool.prepare_store(a, "r1", [key(0), key(1)], [position(0), position(1)])
    assert result is not None
    keys_to_store, chunk_ids, keys_to_retry = result
    assert keys_to_retry == []
    assert keys_to_store == [key(0), key(1)]
    assert sorted(chunk_ids) == [0, 1]
    assert a.writes == {key(0), key(1)}
    assert stats(pool, a)["num_write_pending_chunks"] == 2
    check(pool)

    pool.complete_store(a, [key(0), key(1)], success=True)
    assert a.writes == set()
    assert stats(pool, a)["num_evictable_chunks"] == 2
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    check(pool)


def test_a_failed_store_frees_its_chunks(pool, a):
    pool.prepare_store(a, "r1", [key(0)], [position(0)])
    pool.complete_store(a, [key(0)], success=False)
    assert lookup(pool, a, "r2", 0) is LookupResult.MISS
    assert stats(pool, a)["num_free_chunks"] == 4
    check(pool)


def test_a_repeated_completion_changes_nothing(pool, a):
    keys_to_store, _, _ = store(pool, a, "r1", [0])
    pool.complete_store(a, keys_to_store, success=False)
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    check(pool)


def test_a_client_cannot_complete_another_clients_write(pool, a, b):
    pool.prepare_store(a, "r1", [key(0)], [position(0)])
    pool.complete_store(b, [key(0)], success=False)
    assert key(0) in a.writes
    assert lookup(pool, b, "r2", 0) is LookupResult.HIT_PENDING
    check(pool)


def test_a_key_already_in_the_pool_is_not_handed_out_again(pool, a, b):
    store(pool, a, "r1", [0])
    result = pool.prepare_store(b, "r2", [key(0)], [position(0)])
    assert result is not None
    assert result[0] == []
    # A completion for it is not among the client's writes.
    pool.complete_store(b, [key(0)], success=False)
    assert lookup(pool, a, "r3", 0) is LookupResult.HIT
    check(pool)


def test_a_key_being_written_is_not_handed_out_to_another_client(pool, a, b):
    pool.prepare_store(a, "r1", [key(0)], [position(0)])
    result = pool.prepare_store(b, "r2", [key(0)], [position(0)])
    assert result is not None
    assert result[0] == []


def test_no_chunks_while_every_chunk_is_held(pool, a):
    store(pool, a, "r1", [0, 1, 2, 3])
    assert commit(pool, a, "r2", 0, 1, 2, 3)
    assert pool.prepare_store(a, "r3", [key(4)], [position(4)]) == ([], [], [key(4)])
    assert a.writes == set()
    check(pool)


def test_an_offer_that_does_not_fit_stores_its_first_keys_and_retries_the_rest(pool, a):
    ids = [4, 5, 6, 7, 8, 9]
    result = pool.prepare_store(a, "r1", [key(i) for i in ids], [position(i) for i in ids])
    assert result is not None
    keys_to_store, chunk_ids, keys_to_retry = result
    assert keys_to_store == [key(i) for i in (4, 5, 6, 7)]
    assert len(chunk_ids) == 4
    assert keys_to_retry == [key(8), key(9)]
    assert a.writes == set(keys_to_store)
    check(pool)


def test_an_offer_that_does_not_fit_evicts_every_idle_chunk_of_every_client(pool, a, b):
    store(pool, b, "r1", [0, 1, 2, 3])
    commit(pool, b, "r2", 0)  # pinned, so not evictable
    ids = [4, 5, 6, 7]
    result = pool.prepare_store(a, "r3", [key(i) for i in ids], [position(i) for i in ids])
    assert result is not None
    keys_to_store, _, keys_to_retry = result
    assert keys_to_store == [key(4), key(5), key(6)]
    assert keys_to_retry == [key(7)]
    assert [lookup(pool, a, "r4", i) for i in (1, 2, 3)] == [LookupResult.MISS] * 3
    assert lookup(pool, a, "r4", 0) is LookupResult.HIT
    check(pool)


def test_get_stats_reports_the_batchs_allocation_sizes_and_clears_them(pool, a):
    for n in range(3):
        store(pool, a, f"r{n}", [n])
    assert pool.manager.allocation_sizes_in_current_batch == [1, 1, 1]
    pool.get_stats()
    assert pool.manager.allocation_sizes_in_current_batch == []


# --- Demand -------------------------------------------------------------------


def test_a_commit_records_no_demand(pool, a):
    store(pool, a, "r1", [0])
    assert commit(pool, a, "r2", 0)
    chunk = pool.manager._policy.get(key(0))
    assert chunk is not None and not chunk.ever_used


def test_a_load_records_the_demand(pool, a):
    store(pool, a, "r1", [0])
    assert commit(pool, a, "r2", 0)
    assert pool.prepare_load(a, "r2", [key(0)], [position(0)])
    chunk = pool.manager._policy.get(key(0))
    assert chunk is not None and chunk.ever_used


# --- Sharing ----------------------------------------------------------------------


def test_clients_share_chunks(pool, a, b):
    store(pool, a, "r1", [0])
    assert lookup(pool, b, "r2", 0) is LookupResult.HIT


def test_eviction_is_shared_across_clients(pool, a, b):
    store(pool, a, "r1", [0, 1])
    store(pool, b, "r2", [2, 3])
    # Three chunks are needed: the oldest, both a's, and one of b's.
    result = pool.prepare_store(a, "r3", [key(4), key(5), key(6)], [None, None, None])
    assert result is not None
    assert [lookup(pool, a, "r4", i) for i in (0, 1)] == [LookupResult.MISS, LookupResult.MISS]
    assert [lookup(pool, b, "r5", i) for i in (2, 3)].count(LookupResult.HIT) == 1
    check(pool)


def test_a_pinned_chunk_is_not_evicted_by_another_clients_store(pool, a, b):
    store(pool, a, "r1", [0, 1, 2, 3])
    commit(pool, a, "r2", 3)  # the chunk LRU would evict first
    store(pool, b, "r3", [4])
    assert lookup(pool, a, "r4", 3) is LookupResult.HIT
    assert lookup(pool, a, "r4", 2) is LookupResult.MISS
    check(pool)


# --- Requests and leaving ---------------------------------------------------------


def test_request_finished_forgets_the_request(pool, a):
    store(pool, a, "r1", [0])
    assert "r1" in a.requests
    pool.request_finished(a, "r1")
    assert a.requests == {}


def test_a_client_that_leaves_releases_everything(pool, a, b):
    store(pool, a, "r1", [0, 1])
    commit(pool, a, "r2", 0)
    commit(pool, a, "r4", 1)
    pool.prepare_load(a, "r4", [key(1)], [position(1)])
    pool.prepare_store(a, "r3", [key(2)], [position(2)])

    pool.detach_client(a.client_id)
    assert list(pool.clients) == ["engine-b"]
    values = stats(pool, b)
    assert values["num_pinned_chunks"] == 0
    assert values["num_write_pending_chunks"] == 0
    assert values["num_evictable_chunks"] == 2
    assert values["num_free_chunks"] == 2
    check(pool)


def test_a_cache_policy_is_loaded_from_its_module_path():
    pool = Pool(
        4,
        "LRUCachePolicy",
        cache_policy_module_path="vllm.v1.kv_offload.cpu.policies.lru",
    )
    assert type(pool.manager._policy) is LRUCachePolicy
    a = add_client(pool, "engine-a")
    store(pool, a, "r1", [0])
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    check(pool)


# --- The same answers as vLLM's manager -------------------------------------------


class _Vanilla:
    """vLLM's CPUOffloadingManager for one engine, called as vLLM's connector calls it."""

    def __init__(self, num_chunks: int, cache_policy: str) -> None:
        self.manager = CPUOffloadingManager(num_chunks, cache_policy=cache_policy)
        self.requests: dict[str, ReqContext] = {}
        self.last_stored: list[bytes] = []

    def _context(self, req_id: str) -> ReqContext:
        return self.requests.setdefault(req_id, ReqContext(req_id=req_id))

    def lookup(self, req_id, i):
        context = self._context(req_id)
        context.set_offload_key_position(key(i), position(i))
        return self.manager.lookup(key(i), context)

    def commit(self, req_id, ids):
        return self.manager.commit_hits([key(i) for i in ids], self._context(req_id)) is not None

    def load(self, req_id, ids):
        return self.manager.prepare_load([key(i) for i in ids], self._context(req_id)).block_ids.tolist()

    def complete_load(self, req_id, ids):
        self.manager.complete_load([key(i) for i in ids], self._context(req_id))

    def end_step(self):
        pass

    def store(self, req_id, ids):
        context = self._context(req_id)
        for i in ids:
            context.set_offload_key_position(key(i), position(i))
        output = self.manager.prepare_store([key(i) for i in ids], context, trigger=StoreTrigger.ON_COMPUTE)
        if output is None:
            return None
        self.last_stored = list(output.keys_to_store)
        return (list(output.keys_to_store), output.store_spec.block_ids.tolist(), list(output.keys_to_retry))

    def complete_store(self):
        self.manager.complete_store(
            self.last_stored, ReqContext(req_id=""), trigger=StoreTrigger.ON_COMPUTE, success=True
        )

    def finish(self, req_id):
        self.manager.on_request_finished(self.requests.pop(req_id))


class _Shared:
    """The records for one client, called as KVPooldOffloadingManager calls them:
    committed keys not loaded in their step are released at its end."""

    def __init__(self, num_chunks: int, cache_policy: str) -> None:
        self.pool = make_pool(num_chunks, cache_policy)
        self.client = add_client(self.pool, "engine-a")
        self.step_commits: Counter[bytes] = Counter()
        self.chunk_ids: dict[int, int] = {}
        self.last_stored: list[bytes] = []

    def lookup(self, req_id, i):
        return self.pool.lookup(self.client, req_id, key(i))

    def commit(self, req_id, ids):
        chunk_ids = self.pool.commit_hits(self.client, req_id, [key(i) for i in ids])
        if chunk_ids is None:
            return False
        self.chunk_ids.update(zip(ids, chunk_ids, strict=True))
        self.step_commits.update(key(i) for i in ids)
        return True

    def load(self, req_id, ids):
        """The chunk ids the commit returned, as the client hands them to the engine."""
        self.step_commits.subtract(key(i) for i in ids)
        assert self.pool.prepare_load(self.client, req_id, [key(i) for i in ids], [position(i) for i in ids])
        return [self.chunk_ids[i] for i in ids]

    def complete_load(self, req_id, ids):
        self.pool.complete_load(self.client, [key(i) for i in ids])

    def end_step(self):
        self.pool.release_hits(self.client, [(k, n) for k, n in self.step_commits.items() if n > 0])
        self.step_commits.clear()

    def store(self, req_id, ids):
        result = self.pool.prepare_store(self.client, req_id, [key(i) for i in ids], [position(i) for i in ids])
        if result is None:
            return None
        self.last_stored = result[0]
        return result

    def complete_store(self):
        self.pool.complete_store(self.client, self.last_stored, success=True)

    def finish(self, req_id):
        self.pool.request_finished(self.client, req_id)


def _step(req_id: str, looked_up: list[int], loaded: list[int]) -> list[tuple]:
    """One scheduler step for one request: lookups, the commit of the keys to
    load and their load, the step's end, and the load's completion."""
    ops: list[tuple] = [("lookup", req_id, i) for i in looked_up]
    if loaded:
        ops.append(("commit", req_id, loaded))
        ops.append(("load", req_id, loaded))
    ops.append(("end_step",))
    if loaded:
        ops.append(("complete_load", req_id, loaded))
    return ops


SCRIPT: list[tuple] = [
    ("store", "r1", [0, 1, 2, 3]),
    ("complete_store",),
    ("finish", "r1"),
    *_step("r2", [0, 1, 2], [0, 1]),
    ("finish", "r2"),
    ("store", "r3", [4, 5]),
    ("complete_store",),
    ("finish", "r3"),
    *_step("r4", [0, 1, 2, 3, 4, 5], [0]),
    ("finish", "r4"),
    ("store", "r5", [6, 7, 0]),
    ("complete_store",),
    ("finish", "r5"),
    *_step("r6", list(range(8)), []),
    ("finish", "r6"),
    ("store", "r7", [8, 9, 10, 11]),
    ("complete_store",),
    ("finish", "r7"),
    *_step("r8", list(range(12)), []),
    ("finish", "r8"),
]


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_the_same_answers_chunks_and_evictions_as_vllms_manager(cache_policy):
    vanilla = _Vanilla(4, cache_policy)
    shared = _Shared(4, cache_policy)
    for op, *args in SCRIPT:
        expected = getattr(vanilla, op)(*args)
        assert getattr(shared, op)(*args) == expected, (op, *args)
        check(shared.pool)
