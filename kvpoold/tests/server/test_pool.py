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

import itertools

import pytest
from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

from kvpoold.api.v1 import StoreTrigger as APIStoreTrigger
from kvpoold.server.clients import ClientContext
from kvpoold.server.pool import Pool

from .fake_engine import key
from .helpers import Clock
from .invariants import check, stats


def position(i: int) -> int:
    return 16 * (i + 1)


LEASE_SECONDS = 30.0
TRANSFER_TIMEOUT_SECONDS = 300.0


def make_pool(num_chunks: int = 4, cache_policy: str = "lru") -> Pool:
    return Pool(num_chunks, cache_policy, LEASE_SECONDS, TRANSFER_TIMEOUT_SECONDS)


def add_client(pool: Pool, client_id: str) -> ClientContext:
    return pool.attach_client(client_id)


def lookup(pool: Pool, client: ClientContext, req_id: str, i: int) -> LookupResult:
    return pool.lookup(client, req_id, key(i))


clock = Clock()
"""The time the pool's records see; tests advance it to reach a deadline."""

_call_ids = itertools.count(1)
"""The call ids of the ``PrepareStore`` and ``CommitHits`` requests the tests send."""
_commit_call_ids: dict[tuple[str, str], int] = {}
"""Each request's latest commit, by client and request: its call id."""
_store_call_ids: dict[tuple[str, str], int] = {}
"""Each request's latest store, by client and request: its call id."""


def store_call(
    pool: Pool,
    client: ClientContext,
    req_id: str,
    ids: list[int],
    *,
    trigger: APIStoreTrigger = "on_compute",
    drain: bool = False,
):
    """Send a ``PrepareStore`` for the keys with a call id of its own."""
    store_call_id = _store_call_ids[client.client_id, req_id] = next(_call_ids)
    return pool.prepare_store(
        client,
        req_id,
        [key(i) for i in ids],
        [position(i) for i in ids],
        store_call_id=store_call_id,
        trigger=trigger,
        now=clock.now,
        drain=drain,
    )


def store(pool: Pool, client: ClientContext, req_id: str, ids: list[int]):
    """Store the keys and complete the store; return the keys stored, their chunk
    ids and the keys to offer again."""
    result = store_call(pool, client, req_id, ids)
    assert result is not None
    finish_store(pool, client, req_id, result[0])
    return result


def finish_store(pool: Pool, client: ClientContext, req_id: str, keys: list[bytes], success: bool = True) -> None:
    """Complete the request's latest store, naming it by its call id."""
    pool.complete_store(client, _store_call_ids.get((client.client_id, req_id)), keys, success)


def commit(pool: Pool, client: ClientContext, req_id: str, *ids: int) -> list[int] | None:
    """Commit the request to the keys, as a ``CommitHits`` with a call id of its own."""
    commit_call_id = _commit_call_ids[client.client_id, req_id] = next(_call_ids)
    return pool.commit_hits(client, req_id, [key(i) for i in ids], commit_call_id=commit_call_id, now=clock.now)


def load(pool: Pool, client: ClientContext, req_id: str, *ids: int) -> bool:
    """Load the keys from the request's latest commit, if it has one."""
    return pool.prepare_load(
        client,
        req_id,
        [key(i) for i in ids],
        [position(i) for i in ids],
        commit_call_id=_commit_call_ids.get((client.client_id, req_id), 0),
        now=clock.now,
    )


def complete(pool: Pool, client: ClientContext, req_id: str, *ids: int) -> None:
    """Complete the load from the request's latest commit, naming it by its call id."""
    pool.complete_load(client, _commit_call_ids.get((client.client_id, req_id)), [key(i) for i in ids])


def any_pins(pool: Pool) -> bool:
    """Whether any attached or departed client holds a pin or a write."""
    return any(not client.is_empty for client in [*pool.clients.values(), *pool.departed])


def pins(client: ClientContext) -> dict[bytes, int]:
    """The client's pins per key: from its loads and from its commits."""
    counts: dict[bytes, int] = {}
    for held in [*client.loads.values(), *client.commits.values()]:
        for pinned in held.keys:
            counts[pinned] = counts.get(pinned, 0) + 1
    return counts


def release(pool: Pool, client: ClientContext, req_id: str) -> None:
    """Release the request's latest commit."""
    pool.release(client, _commit_call_ids[client.client_id, req_id])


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
    assert store_call(pool, a, "r1", [2]) is not None
    assert lookup(pool, a, "r3", 2) is LookupResult.HIT_PENDING
    assert pins(a) == {}
    assert stats(pool, a)["num_pinned_chunks"] == 0
    check(pool)


def test_a_commit_that_names_a_key_twice_pins_it_once(pool, a):
    """The commit records one pin per key, so it takes one: a second pin would be
    held by no record, and nothing would ever release it."""
    _, chunk_ids, _ = store(pool, a, "r1", [0, 1])
    assert commit(pool, a, "r2", 0, 1, 0) == [chunk_ids[0], chunk_ids[1], chunk_ids[0]]
    assert pins(a) == {key(0): 1, key(1): 1}
    release(pool, a, "r2")
    assert stats(pool, a)["num_pinned_chunks"] == 0, "the release frees every pin the commit took"
    check(pool)


def test_a_commit_pins_every_key_for_the_client(pool, a):
    store(pool, a, "r1", [0, 1])
    assert commit(pool, a, "r2", 0, 1)
    assert pins(a) == {key(0): 1, key(1): 1}
    assert stats(pool, a)["num_pinned_chunks"] == 2
    check(pool)


@pytest.mark.parametrize("unreadable", ["missing", "pending"])
def test_a_commit_with_a_key_that_is_not_readable_pins_nothing(pool, a, unreadable):
    store(pool, a, "r1", [0])
    if unreadable == "pending":
        assert store_call(pool, a, "r1", [1]) is not None
    assert not commit(pool, a, "r2", 0, 1)
    assert pins(a) == {}
    assert stats(pool, a)["num_pinned_chunks"] == 0
    check(pool)


def test_an_empty_commit_pins_nothing(pool, a):
    assert not commit(pool, a, "r1")
    check(pool)


def test_the_commit_pin_carries_the_load_until_complete_load(pool, a):
    _, chunk_ids, _ = store(pool, a, "r1", [0, 1])
    assert commit(pool, a, "r2", 0, 1) == chunk_ids
    assert load(pool, a, "r2", 0, 1)
    assert pins(a) == {key(0): 1, key(1): 1}
    assert stats(pool, a)["num_pinned_chunks"] == 2
    check(pool)

    complete(pool, a, "r2", 0, 1)
    assert pins(a) == {}
    assert stats(pool, a)["num_evictable_chunks"] == 2
    check(pool)


def test_a_load_keeps_another_clients_pin(pool, a, b):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    commit(pool, b, "r3", 0)
    load(pool, a, "r2", 0)
    assert (pins(a), pins(b)) == ({key(0): 1}, {key(0): 1})
    check(pool)

    complete(pool, a, "r2", 0)
    assert stats(pool, a)["num_pinned_chunks"] == 1
    check(pool)


def test_a_key_is_loaded_from_its_commit_once(pool, a):
    """A commit pins one unit of ``ref_cnt`` per key, not per name, so its key loads
    once: a second load of it has no pin to take."""
    store(pool, a, "r1", [0, 1])
    commit(pool, a, "r2", 0, 1)
    assert pins(a) == {key(0): 1, key(1): 1}
    assert load(pool, a, "r2", 0)
    assert not load(pool, a, "r2", 0), "the commit's one pin on the key is gone"
    # Naming the key twice in one load does not make two pins of it either.
    assert not load(pool, a, "r2", 0, 0)
    assert pins(a) == {key(0): 1, key(1): 1}, "the load kept its own pin"
    check(pool)


def test_a_load_of_a_key_its_commit_did_not_pin_is_refused(pool, a, b):
    store(pool, a, "r1", [0, 1])
    lookup(pool, a, "r2", 0)  # a lookup is not a commit
    assert not load(pool, a, "r2", 0)
    # Another client's pin on the key is not this client's.
    commit(pool, b, "r3", 0)
    assert not load(pool, a, "r2", 0)
    # Nor is the client's pin from another request's commit.
    commit(pool, a, "r4", 0)
    commit(pool, a, "r2", 1)
    assert not load(pool, a, "r2", 0)
    check(pool)


def test_releasing_a_commit_releases_its_own_pins(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    commit(pool, a, "r3", 0)
    assert pins(a)[key(0)] == 2

    release(pool, a, "r2")
    assert pins(a)[key(0)] == 1
    check(pool)

    # A commit released already has nothing left to release.
    release(pool, a, "r2")
    assert pins(a)[key(0)] == 1
    release(pool, a, "r3")
    assert pins(a) == {}
    check(pool)


def test_releasing_a_commit_keeps_the_pins_its_load_took(pool, a):
    store(pool, a, "r1", [0, 1])
    commit(pool, a, "r2", 0, 1)
    assert load(pool, a, "r2", 0)

    release(pool, a, "r2")
    assert pins(a) == {key(0): 1}
    complete(pool, a, "r2", 0)
    assert pins(a) == {}
    check(pool)


def test_a_pin_is_held_until_the_client_releases_it(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    store(pool, a, "r3", [1, 2, 3])
    assert store_call(pool, a, "r4", [4]) is not None  # evicts 1, 2 or 3
    assert lookup(pool, a, "r5", 0) is LookupResult.HIT
    check(pool)


# --- Writes -------------------------------------------------------------------


def test_a_successful_store_makes_its_keys_evictable(pool, a):
    result = store_call(pool, a, "r1", [0, 1])
    assert result is not None
    keys_to_store, chunk_ids, keys_to_retry = result
    assert keys_to_retry == []
    assert keys_to_store == [key(0), key(1)]
    assert sorted(chunk_ids) == [0, 1]
    assert set(a.writes) == {key(0), key(1)}
    assert stats(pool, a)["num_write_pending_chunks"] == 2
    check(pool)

    finish_store(pool, a, "r1", [key(0), key(1)])
    assert set(a.writes) == set()
    assert stats(pool, a)["num_evictable_chunks"] == 2
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    check(pool)


def test_a_failed_store_frees_its_chunks(pool, a):
    store_call(pool, a, "r1", [0])
    finish_store(pool, a, "r1", [key(0)], success=False)
    assert lookup(pool, a, "r2", 0) is LookupResult.MISS
    assert stats(pool, a)["num_free_chunks"] == 4
    check(pool)


def test_a_repeated_completion_changes_nothing(pool, a):
    keys_to_store, _, _ = store(pool, a, "r1", [0])
    finish_store(pool, a, "r1", keys_to_store, success=False)
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    check(pool)


def test_a_client_cannot_complete_another_clients_write(pool, a, b):
    store_call(pool, a, "r1", [0])
    # Even naming the call: it is a's, not b's.
    pool.complete_store(b, _store_call_ids["engine-a", "r1"], [key(0)], success=False)
    assert key(0) in a.writes
    assert lookup(pool, b, "r2", 0) is LookupResult.HIT_PENDING
    check(pool)


def test_a_key_already_in_the_pool_is_not_handed_out_again(pool, a, b):
    store(pool, a, "r1", [0])
    result = store_call(pool, b, "r2", [0])
    assert result is not None
    assert result[0] == []
    # A completion for it is not among the client's writes.
    finish_store(pool, b, "r2", [key(0)], success=False)
    assert lookup(pool, a, "r3", 0) is LookupResult.HIT
    check(pool)


def test_a_store_that_reserves_nothing_is_not_recorded(pool, a, b):
    """A plan with no keys to store holds no chunk, so its lease never starts a
    reclaim."""
    store(pool, a, "r1", [0])
    result = store_call(pool, b, "r2", [0])
    assert result is not None and result[0] == []
    assert b.stores == {} and b.writes == {}
    pool.sweep(clock.now + LEASE_SECONDS)
    assert pool.reclaims == []
    check(pool)


def test_a_key_being_written_is_not_handed_out_to_another_client(pool, a, b):
    store_call(pool, a, "r1", [0])
    result = store_call(pool, b, "r2", [0])
    assert result is not None
    assert result[0] == []


def test_no_chunks_while_every_chunk_is_held(pool, a):
    store(pool, a, "r1", [0, 1, 2, 3])
    assert commit(pool, a, "r2", 0, 1, 2, 3)
    assert store_call(pool, a, "r3", [4]) == ([], [], [key(4)])
    assert set(a.writes) == set()
    check(pool)


def test_an_offer_that_does_not_fit_stores_its_first_keys_and_retries_the_rest(pool, a):
    ids = [4, 5, 6, 7, 8, 9]
    result = store_call(pool, a, "r1", ids)
    assert result is not None
    keys_to_store, chunk_ids, keys_to_retry = result
    assert keys_to_store == [key(i) for i in (4, 5, 6, 7)]
    assert len(chunk_ids) == 4
    assert keys_to_retry == [key(8), key(9)]
    assert set(a.writes) == set(keys_to_store)
    check(pool)


def reserve(
    pool: Pool,
    client: ClientContext,
    req_id: str,
    ids: list[int],
    *,
    store_call_id: int,
    trigger: APIStoreTrigger = "on_compute",
) -> None:
    """Reserve a store the caller releases by its call id, and leave it pending."""
    result = pool.prepare_store(
        client,
        req_id,
        [key(i) for i in ids],
        [position(i) for i in ids],
        store_call_id=store_call_id,
        trigger=trigger,
        now=clock.now,
    )
    assert result is not None and result[0] == [key(i) for i in ids]


def test_releasing_a_store_frees_only_its_own_reservation(pool, a):
    reserve(pool, a, "r1", [0, 1], store_call_id=7)
    reserve(pool, a, "r2", [2], store_call_id=8)

    pool.release(a, 7)

    assert a.writes == {key(2): 8}
    assert a.stores[8].trigger is StoreTrigger.ON_COMPUTE
    assert [lookup(pool, a, "r3", i) for i in (0, 1, 2)] == [
        LookupResult.MISS,
        LookupResult.MISS,
        LookupResult.HIT_PENDING,
    ]
    assert stats(pool, a)["num_free_chunks"] == 3
    check(pool)


def test_releasing_a_store_keeps_the_keys_it_already_completed(pool, a):
    reserve(pool, a, "r1", [0, 1], store_call_id=7)
    pool.complete_store(a, 7, [key(0)], success=True)

    pool.release(a, 7)

    assert a.writes == {}
    assert [lookup(pool, a, "r2", i) for i in (0, 1)] == [LookupResult.HIT, LookupResult.MISS]
    check(pool)


def test_releasing_an_unknown_store_changes_nothing(pool, a):
    reserve(pool, a, "r1", [0], store_call_id=7)
    pool.release(a, 99)
    assert a.writes == {key(0): 7}
    assert a.stores[7].trigger is StoreTrigger.ON_COMPUTE
    check(pool)


def test_a_handoff_store_completes_under_its_own_trigger(pool, a):
    reserve(pool, a, "r1", [0], store_call_id=7, trigger="on_handoff")
    assert a.writes == {key(0): 7}
    assert a.stores[7].trigger is StoreTrigger.ON_HANDOFF
    pool.complete_store(a, 7, [key(0)], success=True)
    assert a.writes == {}
    assert lookup(pool, a, "r2", 0) is LookupResult.HIT
    check(pool)


@pytest.mark.parametrize("drain", [False, True])
def test_a_drain_does_not_evict_its_own_requests_chunks(pool, a, drain):
    store(pool, a, "r1", [0, 1])
    ids = [2, 3, 4, 5]
    result = store_call(pool, a, "r1", ids, drain=drain)
    assert result is not None
    keys_to_store, _, keys_to_retry = result
    if drain:
        # The request's stored prefix stays, so only the free chunks take the offer.
        assert (keys_to_store, keys_to_retry) == ([key(2), key(3)], [key(4), key(5)])
    else:
        assert (keys_to_store, keys_to_retry) == ([key(i) for i in ids], [])
    check(pool)


def test_an_offer_that_does_not_fit_evicts_every_idle_chunk_of_every_client(pool, a, b):
    store(pool, b, "r1", [0, 1, 2, 3])
    commit(pool, b, "r2", 0)  # pinned, so not evictable
    ids = [4, 5, 6, 7]
    result = store_call(pool, a, "r3", ids)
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
    assert load(pool, a, "r2", 0)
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
    result = store_call(pool, a, "r3", [4, 5, 6])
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
    load(pool, a, "r4", 1)
    store_call(pool, a, "r3", [2])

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
        self.positions: dict[str, dict[bytes, int]] = {}
        """Each request's key positions, which the connector puts in the context
        it makes for every call."""
        self.last_stored: list[bytes] = []

    def _context(self, req_id: str, ids=()) -> ReqContext:
        positions = self.positions.setdefault(req_id, {})
        positions.update((key(i), position(i)) for i in ids)
        return ReqContext(req_id=req_id, _offload_key_positions=positions)

    def lookup(self, req_id, i):
        return self.manager.lookup(key(i), self._context(req_id, [i]))

    def commit(self, req_id, ids):
        return self.manager.commit_hits([key(i) for i in ids], self._context(req_id)) is not None

    def load(self, req_id, ids):
        return self.manager.prepare_load([key(i) for i in ids], self._context(req_id)).block_ids.tolist()

    def complete_load(self, req_id, ids):
        self.manager.complete_load([key(i) for i in ids], self._context(req_id))

    def end_step(self):
        pass

    def store(self, req_id, ids):
        output = self.manager.prepare_store(
            [key(i) for i in ids], self._context(req_id, ids), trigger=StoreTrigger.ON_COMPUTE
        )
        if output is None:
            return None
        self.last_stored = list(output.keys_to_store)
        return (list(output.keys_to_store), output.store_spec.block_ids.tolist(), list(output.keys_to_retry))

    def complete_store(self):
        self.manager.complete_store(
            self.last_stored, ReqContext(req_id=""), trigger=StoreTrigger.ON_COMPUTE, success=True
        )

    def finish(self, req_id):
        self.manager.on_request_finished(self._context(req_id))
        del self.positions[req_id]


class _Shared:
    """The records for one client, called as KVPooldOffloadingManager calls them:
    committed keys not loaded in their step are released at its end."""

    def __init__(self, num_chunks: int, cache_policy: str) -> None:
        self.pool = make_pool(num_chunks, cache_policy)
        self.client = add_client(self.pool, "engine-a")
        self.step_commits: list[int] = []
        """The call ids of the step's commits."""
        self.commit_call_ids: dict[str, int] = {}
        self.chunk_ids: dict[int, int] = {}
        self.last_stored: list[bytes] = []

    def lookup(self, req_id, i):
        return self.pool.lookup(self.client, req_id, key(i))

    def commit(self, req_id, ids):
        commit_call_id = next(_call_ids)
        chunk_ids = self.pool.commit_hits(
            self.client, req_id, [key(i) for i in ids], commit_call_id=commit_call_id, now=clock.now
        )
        if chunk_ids is None:
            return False
        self.chunk_ids.update(zip(ids, chunk_ids, strict=True))
        self.commit_call_ids[req_id] = commit_call_id
        self.step_commits.append(commit_call_id)
        return True

    def load(self, req_id, ids):
        """The chunk ids the commit returned, as the client hands them to the engine."""
        assert self.pool.prepare_load(
            self.client,
            req_id,
            [key(i) for i in ids],
            [position(i) for i in ids],
            commit_call_id=self.commit_call_ids[req_id],
            now=clock.now,
        )
        return [self.chunk_ids[i] for i in ids]

    def complete_load(self, req_id, ids):
        self.pool.complete_load(self.client, self.commit_call_ids[req_id], [key(i) for i in ids])

    def end_step(self):
        for commit_call_id in self.step_commits:
            self.pool.release(self.client, commit_call_id)
        self.step_commits.clear()

    def store(self, req_id, ids):
        result = store_call(self.pool, self.client, req_id, ids)
        if result is None:
            return None
        self.last_stored = (req_id, result[0])
        return result

    def complete_store(self):
        finish_store(self.pool, self.client, *self.last_stored)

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


# --- Leases, reclaim and the transfer timeout -------------------------------------


def test_two_commits_on_one_key_load_one_and_complete_it_frees_the_load_pin(pool, a):
    """The completion names the load's call, so exactly that load's pin goes, and
    the other commit keeps its own pin on the same key."""
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    commit(pool, a, "r3", 0)
    assert load(pool, a, "r3", 0)
    assert pins(a) == {key(0): 2}

    complete(pool, a, "r3", 0)
    assert pins(a) == {key(0): 1}, "one pin is left"
    assert a.loads == {}, "and it is not a load pin"
    assert a.commits, "it is the commit the load did not take"
    check(pool)


def test_a_commit_lease_ends_and_the_sweep_starts_a_reclaim(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)

    pool.sweep(clock.now + LEASE_SECONDS - 1)
    assert pool.reclaims == [], "the lease has not ended"

    pool.sweep(clock.now + LEASE_SECONDS)
    assert pool.reclaims == [("engine-a", _commit_call_ids["engine-a", "r2"])]
    assert a.commits, "a reclaim asks; it does not free"
    check(pool)


def test_a_reclaim_answered_with_a_release_frees_the_pins(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    pool.sweep(clock.now + LEASE_SECONDS)
    assert pool.reclaims

    release(pool, a, "r2")
    assert pins(a) == {}
    check(pool)


def test_an_unanswered_reclaim_frees_the_pins_at_the_transfer_timeout(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    sent_at = clock.now + LEASE_SECONDS
    pool.sweep(sent_at)
    assert a.commits

    # Just short of the timeout: still held.
    pool.sweep(sent_at + TRANSFER_TIMEOUT_SECONDS - 1)
    assert a.commits, "a copy may still be on its way"

    pool.sweep(sent_at + TRANSFER_TIMEOUT_SECONDS)
    assert a.commits == {}, "the engine is hung or dead"
    assert pins(a) == {}
    check(pool)


def test_a_load_that_never_completes_is_freed_at_the_transfer_timeout(pool, a):
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    load(pool, a, "r2", 0)
    started_at = clock.now

    pool.sweep(started_at + TRANSFER_TIMEOUT_SECONDS - 1)
    assert a.loads, "a copy may still be reading"

    pool.sweep(started_at + TRANSFER_TIMEOUT_SECONDS)
    assert a.loads == {}
    check(pool)


def test_a_late_completion_of_an_expired_load_keeps_another_loads_pin(pool, a):
    """The sweep released a hung load's pin; when that load completes after all, it
    names a call the server no longer holds, so the pin of a load still copying the
    same chunk stays."""
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    load(pool, a, "r2", 0)
    pool.sweep(clock.now + TRANSFER_TIMEOUT_SECONDS)
    assert a.loads == {}, "the hung load expired"

    commit(pool, a, "r3", 0)
    load(pool, a, "r3", 0)
    complete(pool, a, "r2", 0)  # the hung load completes late
    assert pins(a) == {key(0): 1}, "the live load keeps its pin"
    assert stats(pool, a)["num_pinned_chunks"] == 1, "and vLLM still counts it"
    check(pool)


def test_a_late_completion_of_an_expired_store_keeps_a_new_stores_write(pool, a):
    """The server failed a hung store; the client then reserves the same key again in
    a new store. When the hung store completes after all, it names a call the server
    no longer holds, so the new store's write stays pending until its own copy
    completes, rather than becoming readable while it is still being written."""
    reserve(pool, a, "r1", [0], store_call_id=7)
    pool.sweep(clock.now + LEASE_SECONDS)  # reclaims store 7
    pool.sweep(clock.now + LEASE_SECONDS + TRANSFER_TIMEOUT_SECONDS)  # and fails it
    assert a.stores == {}

    reserve(pool, a, "r2", [0], store_call_id=8)
    pool.complete_store(a, 7, [key(0)], success=True)  # store 7 completes late
    assert a.writes == {key(0): 8}, "the new store's write is still pending"
    assert stats(pool, a)["num_write_pending_chunks"] == 1

    pool.complete_store(a, 8, [key(0)], success=True)
    assert a.writes == {}
    assert lookup(pool, a, "r3", 0) is LookupResult.HIT
    check(pool)


def test_a_load_completed_in_parts_keeps_its_other_pins(pool, a):
    store(pool, a, "r1", [0, 1])
    commit(pool, a, "r2", 0, 1)
    load(pool, a, "r2", 0, 1)

    complete(pool, a, "r2", 0)
    assert pins(a) == {key(1): 1}, "the key still being copied stays pinned"
    complete(pool, a, "r2", 1)
    assert a.loads == {}
    check(pool)


def test_a_completion_with_no_load_pin_changes_nothing(pool, a):
    store(pool, a, "r1", [0])
    pool.complete_load(a, None, [key(0)])
    assert a.loads == {}
    check(pool)


def test_a_detected_disconnect_frees_nothing_until_the_transfer_timeout(pool, a):
    """Asserted on vLLM's ref_cnt, not on the server's records: the chunks must stay
    pinned until no copy can be using them."""
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    load(pool, a, "r2", 0)

    pool.disconnect_client("engine-a", clock.now)
    assert "engine-a" not in pool.clients
    assert any_pins(pool), "the records moved, not freed"
    assert stats(pool, a)["num_pinned_chunks"] == 1, "vLLM still counts the pins"

    pool.sweep(clock.now + TRANSFER_TIMEOUT_SECONDS - 1)
    assert stats(pool, a)["num_pinned_chunks"] == 1

    pool.sweep(clock.now + TRANSFER_TIMEOUT_SECONDS)
    assert not any_pins(pool)
    assert stats(pool, a)["num_pinned_chunks"] == 0, "vLLM released them"
    check(pool)


def test_a_detached_load_pin_keeps_the_loads_own_expiry(pool, a):
    """A load started before the disconnect is freed a transfer timeout after it
    started, not after the disconnect."""
    store(pool, a, "r1", [0])
    commit(pool, a, "r2", 0)
    load(pool, a, "r2", 0)
    started_at = clock.now

    pool.disconnect_client("engine-a", started_at + TRANSFER_TIMEOUT_SECONDS / 2)
    assert stats(pool, a)["num_pinned_chunks"] == 1

    pool.sweep(started_at + TRANSFER_TIMEOUT_SECONDS - 1)
    assert stats(pool, a)["num_pinned_chunks"] == 1, "the copy may still be reading"

    pool.sweep(started_at + TRANSFER_TIMEOUT_SECONDS)
    assert stats(pool, a)["num_pinned_chunks"] == 0, "the load's own timeout, not the disconnect's"
    check(pool)


def test_a_departed_client_is_never_reclaimed_and_is_dropped_once_freed(pool, a):
    """A departed client cannot answer a Reclaim, so none is sent. A commit whose
    Reclaim went out before the disconnect is held a full transfer timeout from the
    disconnect, since its PrepareLoad may have been lost with the connection."""
    store(pool, a, "r1", [0, 1])
    commit(pool, a, "r2", 0)
    pool.sweep(clock.now + LEASE_SECONDS)  # reclaims r2's commit
    assert pool.reclaims
    commit(pool, a, "r3", 1)
    disconnected_at = clock.now + LEASE_SECONDS + 1
    pool.disconnect_client("engine-a", disconnected_at)
    assert pool.departed == [a]

    pool.sweep(disconnected_at + LEASE_SECONDS)
    assert pool.reclaims == [], "r3's lease ended, but a departed client is not asked"
    pool.sweep(disconnected_at + TRANSFER_TIMEOUT_SECONDS - 1)
    assert stats(pool, a)["num_pinned_chunks"] == 2, "both commits are held from the disconnect"

    pool.sweep(disconnected_at + TRANSFER_TIMEOUT_SECONDS)
    assert stats(pool, a)["num_pinned_chunks"] == 0
    assert pool.departed == [], "a departed client holding nothing is forgotten"
    check(pool)


def test_a_store_lease_ends_and_the_sweep_starts_a_reclaim(pool, a):
    """A reservation is reclaimed by the call that made it, like a commit."""
    reserve(pool, a, "r1", [0], store_call_id=7)

    pool.sweep(clock.now + LEASE_SECONDS - 1)
    assert pool.reclaims == [], "the lease has not ended"

    pool.sweep(clock.now + LEASE_SECONDS)
    assert pool.reclaims == [("engine-a", 7)]
    assert set(a.writes) == {key(0)}, "a reclaim asks; it does not free"
    check(pool)


def test_an_unanswered_store_reclaim_fails_the_writes_under_their_trigger(pool, a):
    reserve(pool, a, "r1", [0], store_call_id=7, trigger="on_handoff")
    sent_at = clock.now + LEASE_SECONDS
    pool.sweep(sent_at)
    assert a.writes

    pool.sweep(sent_at + TRANSFER_TIMEOUT_SECONDS - 1)
    assert a.writes, "a copy may still be writing"

    pool.sweep(sent_at + TRANSFER_TIMEOUT_SECONDS)
    assert a.writes == {}
    assert a.stores == {}
    check(pool)


def test_a_departed_clients_write_fails_under_its_own_trigger(pool, a):
    """The trigger a departed client's reservation carried has to survive it: a
    handoff store must not be failed as a compute store."""
    calls: list[tuple[str, list[bytes]]] = []
    real = pool.manager.complete_store

    def spy(keys, context, *, trigger, success):
        calls.append((trigger.name, list(keys)))
        return real(keys, context, trigger=trigger, success=success)

    reserve(pool, a, "r1", [0], store_call_id=7, trigger="on_handoff")
    pool.disconnect_client("engine-a", clock.now)
    pool.manager.complete_store = spy
    try:
        pool.sweep(clock.now + TRANSFER_TIMEOUT_SECONDS)
    finally:
        pool.manager.complete_store = real

    assert pool.departed == []
    assert calls == [("ON_HANDOFF", [key(0)])], "the manager is told the trigger, not a default"
    check(pool)
