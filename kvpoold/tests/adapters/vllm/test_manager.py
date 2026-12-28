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

"""KVPooldOffloadingManager against a running pool server, called as vLLM's connector calls it."""

import time
from collections.abc import Mapping

from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from kvpoold.adapters.vllm.manager import KVPooldOffloadingManager
from kvpoold.adapters.vllm.spec import DetachedLoadSpec, KVPooldOffloadingSpec

from ...server.fake_engine import key
from .conftest import KV_BYTES_PER_BLOCK, POOL_CHUNKS, barrier, kv_caches

SCHEDULE_END = ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=())
TRIGGER = StoreTrigger.ON_COMPUTE


def loaded(keys: list[OffloadKey], request: ReqContext, success: bool = True) -> CompletedTransfer:
    return CompletedTransfer(keys=keys, req_context=request, trigger=None, success=success)


def stored(keys: list[OffloadKey], request: ReqContext, success: bool = True) -> CompletedTransfer:
    return CompletedTransfer(keys=keys, req_context=request, trigger=TRIGGER, success=success)


def settle(manager: KVPooldOffloadingManager, offload_key: OffloadKey, request: ReqContext) -> LookupResult:
    """The key's answer once the server has given one: a lookup answers RETRY
    until its reply arrives."""
    deadline = time.monotonic() + 5
    while (result := manager.lookup(offload_key, request)) is LookupResult.RETRY and time.monotonic() < deadline:
        time.sleep(0.01)
    return result


def commit(
    manager: KVPooldOffloadingManager, keys: list[OffloadKey], request: ReqContext
) -> Mapping[OffloadKey, CacheHitSource] | None:
    """Commit the request to the keys as vLLM does: a commit is taken while its
    reply is on its way, and its keys' lookups answer HIT_PENDING until the pins
    arrive, so vLLM commits again once the server has answered."""
    if manager.commit_hits(keys, request) is None:
        return None
    barrier(manager)
    return manager.commit_hits(keys, request)


def step_end(manager: KVPooldOffloadingManager, *transfers: CompletedTransfer) -> StepResult:
    return manager.on_step_end(StepEndContext(transfers=transfers))


def offer(
    manager: KVPooldOffloadingManager, keys: list[OffloadKey], request: ReqContext, *, drain: bool = False
) -> PrepareStoreOutput | None:
    """Offer computed keys to store as vLLM does: a first offer is answered "retry
    every key" while the server's reply is on its way, so the keys are offered
    again once the server has answered."""
    output = manager.prepare_store(keys, request, trigger=TRIGGER, drain=drain)
    if output is not None and not output.keys_to_store and output.keys_to_retry == keys:
        barrier(manager)
        output = manager.prepare_store(keys, request, trigger=TRIGGER, drain=drain)
    return output


def store(manager: KVPooldOffloadingManager, ids: list[int], req_id: str = "store") -> list[int]:
    request = ReqContext(req_id=req_id)
    output = offer(manager, [key(i) for i in ids], request)
    assert output is not None
    step_end(manager, stored(output.keys_to_store, request))
    # So another engine's lookup that follows sees the chunk as stored, not pending.
    barrier(manager)
    return output.store_spec.chunk_ids.tolist()


# --- The calls -------------------------------------------------------------------


def test_a_stored_key_is_a_hit_that_loads_from_the_chunk_it_was_stored_in(engine, read_stats):
    manager = engine()
    chunk_ids = store(manager, [0, 1])

    request = ReqContext(req_id="load")
    # Readable on the server, and not pinned by the request's commit yet.
    assert [settle(manager, key(i), request) for i in (0, 1)] == [LookupResult.HIT_PENDING] * 2
    assert commit(manager, [key(0), key(1)], request) is not None
    assert [manager.lookup(key(i), request) for i in (0, 1)] == [LookupResult.HIT] * 2
    spec = manager.prepare_load([key(0), key(1)], request)
    manager.on_schedule_end(SCHEDULE_END)

    assert spec.chunk_ids.tolist() == chunk_ids
    assert read_stats(manager)["client_pins"] == 2
    step_end(manager, loaded([key(0), key(1)], request))
    assert read_stats(manager)["client_pins"] == 0


def test_a_key_being_stored_is_a_pending_hit(engine):
    manager = engine()
    assert manager.prepare_store([key(0)], ReqContext(req_id="store"), trigger=TRIGGER) is not None
    assert settle(manager, key(0), ReqContext(req_id="load")) is LookupResult.HIT_PENDING


def positioned(req_id: str, ids: list[int]) -> ReqContext:
    """A request whose keys end at 16 tokens per chunk, as vLLM's context gives them."""
    return ReqContext(req_id=req_id, _offload_key_positions={key(i): 16 * (i + 1) for i in ids})


def test_a_running_requests_store_answers_on_its_next_offer(engine, read_stats):
    manager = engine()
    request = ReqContext(req_id="store")

    first = manager.prepare_store([key(0), key(1)], request, trigger=TRIGGER)
    assert first is not None
    assert (first.keys_to_store, first.keys_to_retry) == ([], [key(0), key(1)])
    assert read_stats(manager)["client_writes"] == 2  # the server reserved them

    second = manager.prepare_store([key(0), key(1)], request, trigger=TRIGGER)
    assert second is not None
    assert (second.keys_to_store, second.keys_to_retry) == ([key(0), key(1)], [])
    assert second.store_spec.chunk_ids.size == 2


def test_an_offer_with_later_chunks_gets_the_earlier_reply_and_retries_the_rest(engine, read_stats):
    manager = engine()
    manager.prepare_store([key(0), key(1)], positioned("store", [0, 1, 2]), trigger=TRIGGER)
    barrier(manager)

    output = manager.prepare_store([key(0), key(1), key(2)], positioned("store", [0, 1, 2]), trigger=TRIGGER)

    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([key(0), key(1)], [key(2)])
    assert read_stats(manager)["client_writes"] == 2


def test_another_offer_gives_the_reservation_back_and_is_sent_again(engine, read_stats):
    manager = engine()
    manager.prepare_store([key(0), key(1)], positioned("store", [0, 1]), trigger=TRIGGER)
    barrier(manager)

    output = manager.prepare_store([key(1)], positioned("store", [1]), trigger=TRIGGER)

    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([], [key(1)])
    # Key 0's chunk is free again; key 1 is reserved again, by the new offer.
    values = read_stats(manager)
    assert values["client_writes"] == 1
    assert values["num_free_chunks"] == POOL_CHUNKS - 1


def test_a_handoff_waits_for_the_server(engine):
    manager = engine()
    output = manager.prepare_store([key(0)], ReqContext(req_id="store"), trigger=StoreTrigger.ON_HANDOFF)
    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([key(0)], [])


def test_a_preempted_requests_reservation_is_given_back(engine, read_stats):
    manager = engine()
    manager.prepare_store([key(0)], ReqContext(req_id="store"), trigger=TRIGGER)
    manager.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=("store",), live_plan_req_ids=()))

    values = read_stats(manager)
    assert values["client_writes"] == 0
    assert values["num_free_chunks"] == POOL_CHUNKS


def test_a_finished_requests_reservation_is_given_back(engine, read_stats):
    manager = engine()
    manager.prepare_store([key(0)], ReqContext(req_id="store"), trigger=TRIGGER)
    manager.on_request_finished(ReqContext(req_id="store"))

    assert read_stats(manager)["client_writes"] == 0


def test_a_drain_is_answered_from_the_running_requests_earlier_reply(engine, read_stats):
    manager = engine()
    manager.prepare_store([key(0)], positioned("store", [0, 1]), trigger=TRIGGER)
    barrier(manager)

    # The request finished: vLLM offers its tail as a drain, with the later chunk.
    output = manager.prepare_store([key(0), key(1)], positioned("store", [0, 1]), trigger=TRIGGER, drain=True)

    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([key(0)], [key(1)])
    assert read_stats(manager)["client_writes"] == 1


def test_a_drain_whose_chunk_dropped_out_gives_the_reservation_back(engine, read_stats):
    manager = engine()
    manager.prepare_store([key(0), key(1)], positioned("store", [0, 1]), trigger=TRIGGER, drain=True)
    barrier(manager)

    # Key 0's GPU block was reused while the drain waited, so vLLM no longer offers it.
    output = manager.prepare_store([key(1)], positioned("store", [1]), trigger=TRIGGER, drain=True)

    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([], [key(1)])
    values = read_stats(manager)
    assert values["client_writes"] == 1  # key 1, reserved again by the new offer
    assert values["num_free_chunks"] == POOL_CHUNKS - 1


def test_a_drain_keeps_the_requests_stored_chunks(engine):
    # vLLM passes drain only for a finished request's tail.
    manager = engine()
    store(manager, [0, 1], req_id="r1")
    keys = [key(i) for i in range(2, POOL_CHUNKS + 2)]
    request = ReqContext(req_id="r1", _offload_key_positions={k: 16 * (i + 3) for i, k in enumerate(keys)})

    output = offer(manager, keys, request, drain=True)

    assert output is not None
    assert output.keys_to_store == keys[: POOL_CHUNKS - 2]
    assert output.keys_to_retry == keys[POOL_CHUNKS - 2 :]


def test_another_engine_hits_a_stored_key(engine):
    a = engine("engine-a")
    b = engine("engine-b")
    store(a, [0])
    request = ReqContext(req_id="load")
    assert settle(b, key(0), request) is LookupResult.HIT_PENDING
    assert commit(b, [key(0)], request) is not None
    assert b.lookup(key(0), request) is LookupResult.HIT


def test_a_full_pool_of_pinned_chunks_stores_nothing_and_retries_the_offer(engine):
    manager = engine()
    store(manager, list(range(POOL_CHUNKS)))
    assert manager.commit_hits([key(i) for i in range(POOL_CHUNKS)], ReqContext(req_id="load")) is not None

    output = offer(manager, [key(100)], ReqContext(req_id="store"))

    assert output is not None
    assert output.keys_to_store == []
    assert output.keys_to_retry == [key(100)]


def test_an_offer_larger_than_the_pool_stores_its_first_keys_and_retries_the_rest(engine, read_stats):
    manager = engine()
    keys = [key(i) for i in range(POOL_CHUNKS + 2)]
    request = ReqContext(
        req_id="store", _offload_key_positions={k: (position + 1) * 16 for position, k in enumerate(keys)}
    )

    output = offer(manager, keys, request)

    assert output is not None
    assert output.keys_to_store == keys[:POOL_CHUNKS]
    assert output.store_spec.chunk_ids.size == POOL_CHUNKS
    assert output.keys_to_retry == keys[POOL_CHUNKS:]
    assert read_stats(manager)["client_writes"] == POOL_CHUNKS


def test_a_failed_store_leaves_no_chunk(engine, read_stats):
    manager = engine()
    request = ReqContext(req_id="store")
    output = offer(manager, [key(0)], request)
    assert output is not None
    step_end(manager, stored(output.keys_to_store, request, success=False))

    assert settle(manager, key(0), ReqContext(req_id="load")) is LookupResult.MISS
    values = read_stats(manager)
    assert values["client_writes"] == 0
    assert values["num_free_chunks"] == POOL_CHUNKS


def test_a_step_reports_no_pending_work_events_or_stats(engine):
    manager = engine()
    store(manager, [0])

    assert manager.on_schedule_end(SCHEDULE_END) is False
    assert step_end(manager) == StepResult()


# --- Committing hits ---------------------------------------------------------------


def test_a_lookup_pins_nothing(engine, read_stats):
    manager = engine()
    store(manager, [0])
    assert settle(manager, key(0), ReqContext(req_id="load")) is LookupResult.HIT_PENDING
    assert read_stats(manager)["client_pins"] == 0


def test_a_commit_pins_its_keys_as_host_hits(engine, read_stats):
    manager = engine()
    store(manager, [0, 1])
    request = ReqContext(req_id="load")
    for i in (0, 1):
        assert settle(manager, key(i), request) is LookupResult.HIT_PENDING

    assert commit(manager, [key(0), key(1)], request) == {
        key(0): CacheHitSource.HOST,
        key(1): CacheHitSource.HOST,
    }
    assert read_stats(manager)["client_pins"] == 2


def test_a_commit_with_a_key_evicted_since_its_lookup_is_refused(engine, read_stats):
    a = engine("engine-a")
    b = engine("engine-b")
    store(a, [0])
    request = ReqContext(req_id="load")
    assert settle(a, key(0), request) is LookupResult.HIT_PENDING
    # Another engine's store evicts the key between the lookup and the commit.
    store(b, list(range(1, POOL_CHUNKS + 1)))
    assert settle(a, key(0), ReqContext(req_id="probe")) is LookupResult.MISS

    # The commit is taken while its reply is on its way, and refused once it arrives.
    assert commit(a, [key(0)], request) is None
    assert read_stats(a)["client_pins"] == 0


def test_an_empty_commit_releases_the_requests_pins(engine, read_stats):
    manager = engine()
    store(manager, [0])
    request = ReqContext(req_id="load")
    assert manager.commit_hits([key(0)], request) is not None
    assert read_stats(manager)["client_pins"] == 1

    assert manager.commit_hits([], request) is None
    assert read_stats(manager)["client_pins"] == 0


# --- Completing the transfers of a step --------------------------------------------


def test_one_step_end_completes_the_steps_loads_and_stores(engine, read_stats):
    manager = engine()
    store(manager, [0])
    loading = ReqContext(req_id="load")
    assert commit(manager, [key(0)], loading) is not None
    manager.prepare_load([key(0)], loading)
    storing = ReqContext(req_id="store-2")
    output = offer(manager, [key(1), key(2)], storing)
    assert output is not None
    manager.on_schedule_end(SCHEDULE_END)
    assert read_stats(manager)["client_pins"] == 1
    assert read_stats(manager)["client_writes"] == 2

    step_end(manager, loaded([key(0)], loading), stored([key(1)], storing), stored([key(2)], storing, success=False))

    values = read_stats(manager)
    assert values["client_pins"] == 0
    assert values["client_writes"] == 0
    other = ReqContext(req_id="other")
    assert [settle(manager, key(i), other) for i in (1, 2)] == [LookupResult.HIT_PENDING, LookupResult.MISS]


def test_a_failed_load_releases_its_pins(engine, read_stats):
    manager = engine()
    store(manager, [0])
    request = ReqContext(req_id="load")
    assert commit(manager, [key(0)], request) is not None
    manager.prepare_load([key(0)], request)
    manager.on_schedule_end(SCHEDULE_END)

    step_end(manager, loaded([key(0)], request, success=False))

    assert read_stats(manager)["client_pins"] == 0


def test_a_load_after_a_detach_is_failed_by_the_workers(engine, read_stats):
    manager = engine()
    store(manager, [0])
    request = ReqContext(req_id="load")
    assert commit(manager, [key(0)], request) is not None
    manager.client._detach("a test detached it")  # as on a timeout or UnknownClient

    assert isinstance(manager.prepare_load([key(0)], request), DetachedLoadSpec)


# --- Config info -------------------------------------------------------------------


def test_the_config_info_labels_are_the_pools_values(engine):
    manager = engine()
    spec = manager._spec

    [info] = manager.config_info()

    assert set(info) == set(KVPooldOffloadingSpec.config_info_keys(spec.extra_config))
    assert info["cpu_num_chunks"] == POOL_CHUNKS
    assert info["cpu_blocks_per_chunk"] == 1
    assert info["cpu_kv_cache_size_bytes"] == POOL_CHUNKS * KV_BYTES_PER_BLOCK
    # max_model_len 512 at 16 tokens per block and one block per chunk: 32 chunks
    # for a full request, so each pool chunk holds 16 tokens.
    assert info["cpu_kv_cache_size_tokens"] == POOL_CHUNKS * 16


def test_an_unattached_manager_reports_what_vllms_base_manager_reports(make_spec):
    # Another chunk size than the pool's, so the server refuses it.
    manager = make_spec(kv_bytes_per_block=2 * KV_BYTES_PER_BLOCK).get_manager()
    try:
        assert manager.config_info() == OffloadingManager.config_info(manager)
    finally:
        manager.shutdown()


# --- Releasing the commits of a step ------------------------------------------------


def test_committed_keys_not_loaded_are_released_at_the_end_of_the_step(engine, read_stats):
    manager = engine()
    store(manager, [0, 1, 2])
    request = ReqContext(req_id="load")
    assert commit(manager, [key(i) for i in (0, 1, 2)], request) is not None
    # Core cut the hit after the commit: only the first key is loaded.
    manager.prepare_load([key(0)], request)
    assert read_stats(manager)["client_pins"] == 3

    manager.on_schedule_end(SCHEDULE_END)
    assert read_stats(manager)["client_pins"] == 1

    step_end(manager, loaded([key(0)], request))
    assert read_stats(manager)["client_pins"] == 0


def test_a_commit_not_loaded_yet_keeps_its_pins_while_its_request_is_live(engine, read_stats):
    manager = engine()
    store(manager, [0])
    # Two requests share the prefix; neither gets device blocks this step.
    assert commit(manager, [key(0)], ReqContext(req_id="a")) is not None
    assert commit(manager, [key(0)], ReqContext(req_id="b")) is not None
    assert read_stats(manager)["client_pins"] == 2

    # vLLM may load either in a later step, and names both live, so the end of the
    # step keeps their pins.
    live = ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=("a", "b"))
    manager.on_schedule_end(live)
    assert read_stats(manager)["client_pins"] == 2

    # An empty commit drops a's, and b's goes when b finishes.
    assert manager.commit_hits([], ReqContext(req_id="a")) is None
    assert read_stats(manager)["client_pins"] == 1
    manager.on_request_finished(ReqContext(req_id="b"))
    assert read_stats(manager)["client_pins"] == 0


def test_a_commit_of_a_request_vllm_no_longer_names_live_is_released(engine, read_stats):
    manager = engine()
    store(manager, [0])
    live = ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=("a",))
    assert commit(manager, [key(0)], ReqContext(req_id="a")) is not None
    assert commit(manager, [key(0)], ReqContext(req_id="b")) is not None
    assert read_stats(manager)["client_pins"] == 2

    # Only a is live: b will not load, so its pin goes now rather than at finish.
    manager.on_schedule_end(live)
    assert read_stats(manager)["client_pins"] == 1


def test_a_commit_waits_for_its_pins_before_its_keys_hit(engine, read_stats):
    manager = engine()
    store(manager, [0])
    request = ReqContext(req_id="load")
    settle(manager, key(0), request)

    assert manager.commit_hits([key(0)], request) is not None
    barrier(manager)
    assert read_stats(manager)["client_pins"] == 1  # the server pinned it
    # The reply is applied by the next call, which then answers from it.
    assert manager.lookup(key(0), request) is LookupResult.HIT
    assert manager.commit_hits([key(0)], request) is not None
    assert manager.prepare_load([key(0)], request).chunk_ids.size == 1


def test_a_preempted_requests_commit_is_released(engine, read_stats):
    manager = engine()
    store(manager, [0])
    assert commit(manager, [key(0)], ReqContext(req_id="load")) is not None
    manager.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=("load",), live_plan_req_ids=()))
    assert read_stats(manager)["client_pins"] == 0


# --- Without the server ---------------------------------------------------------------


def test_an_engine_the_server_refused_misses_every_lookup_and_skips_every_store(make_spec):
    # Another chunk size than the pool's, so the server refuses the scheduler.
    manager = make_spec(kv_bytes_per_block=2 * KV_BYTES_PER_BLOCK).get_manager()
    try:
        assert settle(manager, key(0), ReqContext(req_id="load")) is LookupResult.MISS
        assert manager.prepare_store([key(0)], ReqContext(req_id="store"), trigger=TRIGGER) is None
    finally:
        manager.shutdown()


# --- Leaving -------------------------------------------------------------------------


def test_shutdown_releases_the_engines_pins_at_once(make_spec, engine, read_stats):
    spec = make_spec(engine_id="engine-a")
    spec.create_worker(kv_caches()).shutdown()
    a = spec.get_manager()
    b = engine("engine-b")
    store(a, [0])
    assert a.commit_hits([key(0)], ReqContext(req_id="load")) is not None
    assert read_stats(b)["num_pinned_chunks"] == 1

    a.shutdown()

    # The Leave comes from another socket than b's, so b waits for the server to handle it.
    deadline = time.monotonic() + 5
    while read_stats(b)["num_pinned_chunks"] != 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert read_stats(b)["num_pinned_chunks"] == 0
