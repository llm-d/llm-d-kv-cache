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

"""Serving engines over ZMQ: lookups, loads, stores, leaving and malformed messages."""

import time

from kvpoold.api.v1 import (
    CommitHits,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    Draining,
    Leave,
    Lookup,
    LookupOk,
    NotCommitted,
    PrepareLoad,
    PrepareStore,
    Probe,
    Refused,
    Release,
    RequestFinished,
    StoreSpec,
    UnknownClient,
)

from .conftest import POOL_CHUNKS
from .fake_engine import FakeEngineProcess, key
from .helpers import barrier, commit, lookup, store
from .invariants import check, stats


def read_stats(tier, process: FakeEngineProcess, client_id: str = "engine-a") -> dict[str, int]:
    """The pool's counters and the client's pins and writes, as the server holds
    them after it handled everything ``process`` sent."""
    barrier(process)
    pool = tier.server.pool
    return stats(pool, pool.clients[client_id])


def test_a_stored_key_is_a_hit_that_loads_from_its_chunk(tier, engine):
    scheduler = engine()
    stored = store(scheduler, "r1", [0, 1])
    assert stored.keys_to_store == [key(0), key(1)]

    assert [lookup(scheduler, "r2", i) for i in (0, 1)] == ["hit", "hit"]
    assert read_stats(tier, scheduler)["client_pins"] == 0  # a lookup pins nothing
    committed = commit(scheduler, "r2", [0, 1])
    assert committed is not None
    assert committed.chunk_ids == stored.chunk_ids
    scheduler.send(
        PrepareLoad(req_id="r2", keys=[key(0), key(1)], positions=[None, None], commit_call_id=committed.call_id)
    )
    assert read_stats(tier, scheduler)["client_pins"] == 2

    scheduler.send(
        CompleteTransfers(
            transfers=[CompletedTransfer(keys=[key(0), key(1)], store=False, success=True, call_id=committed.call_id)]
        )
    )
    scheduler.send(RequestFinished(req_id="r2"))
    values = read_stats(tier, scheduler)
    assert values["client_pins"] == 0
    assert values["num_evictable_chunks"] == 2
    assert "r2" not in tier.server.pool.clients["engine-a"].requests


def test_a_key_being_stored_is_a_pending_hit(engine):
    scheduler = engine()
    scheduler.call(PrepareStore, req_id="r1", keys=[key(0)], positions=[None], trigger="on_compute")
    assert lookup(scheduler, "r2", 0) == "hit_pending"


def test_a_commit_of_a_key_that_is_not_readable_pins_nothing(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0])
    reply = scheduler.call(CommitHits, req_id="r2", keys=[key(0), key(1)])
    assert isinstance(reply, NotCommitted)
    assert read_stats(tier, scheduler)["client_pins"] == 0


def test_a_released_commit_releases_its_pins_and_only_its_own(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0])
    first = commit(scheduler, "r2", [0])
    second = commit(scheduler, "r3", [0])
    assert first is not None and second is not None
    assert read_stats(tier, scheduler)["client_pins"] == 2
    scheduler.send(Release(call_id=first.call_id))
    assert read_stats(tier, scheduler)["client_pins"] == 1
    scheduler.send(Release(call_id=second.call_id))
    assert read_stats(tier, scheduler)["client_pins"] == 0


def test_a_released_commit_keeps_the_pins_its_load_took(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0, 1])
    committed = commit(scheduler, "r2", [0, 1])
    assert committed is not None
    scheduler.send(PrepareLoad(req_id="r2", keys=[key(0)], positions=[None], commit_call_id=committed.call_id))
    scheduler.send(Release(call_id=committed.call_id))
    assert read_stats(tier, scheduler)["client_pins"] == 1  # key 0's, until its load completes
    scheduler.send(
        CompleteTransfers(
            transfers=[CompletedTransfer(keys=[key(0)], store=False, success=True, call_id=committed.call_id)]
        )
    )
    assert read_stats(tier, scheduler)["client_pins"] == 0


def test_engines_share_hits(engine):
    a = engine("engine-a")
    b = engine("engine-b")
    store(a, "r1", [0])
    assert lookup(b, "r2", 0) == "hit"


def test_a_released_store_frees_its_chunks(tier, engine):
    scheduler = engine()
    reply = scheduler.call(PrepareStore, req_id="r1", keys=[key(0)], positions=[None], trigger="on_compute")
    assert isinstance(reply, StoreSpec)
    scheduler.send(Release(call_id=reply.call_id))
    values = read_stats(tier, scheduler)
    assert values["client_writes"] == 0
    assert values["num_free_chunks"] == POOL_CHUNKS
    assert lookup(scheduler, "r2", 0) == "miss"


def test_a_store_while_every_chunk_is_pinned_stores_nothing_and_retries_the_offer(engine):
    scheduler = engine()
    store(scheduler, "r1", list(range(POOL_CHUNKS)))
    assert commit(scheduler, "r2", list(range(POOL_CHUNKS)))
    reply = scheduler.call(PrepareStore, req_id="r3", keys=[key(100)], positions=[None], trigger="on_compute")
    assert isinstance(reply, StoreSpec)
    assert (reply.keys_to_store, reply.chunk_ids, reply.keys_to_retry) == ([], [], [key(100)])


def test_one_notice_completes_loads_and_stores_in_order(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0])
    committed = commit(scheduler, "r2", [0])
    assert committed is not None
    scheduler.send(PrepareLoad(req_id="r2", keys=[key(0)], positions=[None], commit_call_id=committed.call_id))
    reserved = scheduler.call(
        PrepareStore, req_id="r3", keys=[key(1), key(2)], positions=[None, None], trigger="on_compute"
    )
    assert read_stats(tier, scheduler)["client_writes"] == 2

    scheduler.send(
        CompleteTransfers(
            transfers=[
                CompletedTransfer(keys=[key(0)], store=False, success=True, call_id=committed.call_id),
                CompletedTransfer(keys=[key(1)], store=True, success=True, call_id=reserved.call_id),
                CompletedTransfer(keys=[key(2)], store=True, success=False, call_id=reserved.call_id),
            ]
        )
    )

    values = read_stats(tier, scheduler)
    assert values["client_pins"] == 0
    assert values["client_writes"] == 0
    assert [lookup(scheduler, "r4", i) for i in (1, 2)] == ["hit", "miss"]


def test_a_load_of_a_key_that_is_not_committed_is_not_recorded(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0])
    lookup(scheduler, "r2", 0)  # a lookup is not a commit
    scheduler.send(PrepareLoad(req_id="r2", keys=[key(0)], positions=[None], commit_call_id=99))
    barrier(scheduler)
    chunk = tier.server.pool.manager._policy.get(key(0))
    assert chunk is not None and not chunk.ever_used


def test_a_load_is_recorded_as_a_use_of_its_keys(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0])
    committed = commit(scheduler, "r2", [0])
    assert committed is not None
    barrier(scheduler)
    chunk = tier.server.pool.manager._policy.get(key(0))
    assert chunk is not None and not chunk.ever_used  # the commit is not a use
    scheduler.send(PrepareLoad(req_id="r2", keys=[key(0)], positions=[None], commit_call_id=committed.call_id))
    barrier(scheduler)
    assert chunk.ever_used


def test_an_engine_that_leaves_releases_its_pins_and_writes(tier, engine):
    a = engine("engine-a")
    b = engine("engine-b")
    store(a, "r1", [0])
    assert commit(a, "r2", [0])
    a.call(PrepareStore, req_id="r3", keys=[key(1)], positions=[None], trigger="on_compute")

    a.send(Leave())
    assert isinstance(a.call(Lookup, req_id="r4", key=key(0)), UnknownClient)
    values = read_stats(tier, b, "engine-b")
    assert values["num_pinned_chunks"] == 0
    assert values["num_write_pending_chunks"] == 0
    assert values["num_clients"] == 1


def test_notices_from_a_process_that_has_not_attached_are_dropped(tier, engine, engine_process):
    scheduler = engine()
    store(scheduler, "r1", [0])
    assert commit(scheduler, "r2", [0])
    stranger = engine_process()
    stranger.send(Release(call_id=1))
    assert isinstance(stranger.call(Lookup, req_id="r3", key=key(0)), UnknownClient)
    assert read_stats(tier, scheduler)["client_pins"] == 1


def test_a_message_that_does_not_decode_is_dropped(engine):
    scheduler = engine()
    scheduler.send_frames([b"", b"\xc1"])  # a byte msgpack does not use
    assert lookup(scheduler, "r1", 0) == "miss"


def test_serve_drains_when_the_stop_arrives(tier, engine):
    engine()
    tier.stop_serving()
    assert tier.server._draining


def test_a_request_queued_when_the_server_drains_is_answered_draining(tier, engine):
    """The server answers what engines already sent, so none of them waits out a call
    timeout, and serves nothing new."""
    scheduler = engine()
    tier.stop_serving()
    call_id = scheduler.next_call_id()
    scheduler.send(Lookup(call_id=call_id, req_id="r1", key=key(0)))
    time.sleep(0.1)  # let the request reach the server's socket
    tier.server.drain()
    reply = scheduler.receive()
    while isinstance(reply, Probe):
        reply = scheduler.receive()
    assert reply == Draining(call_id=call_id)


def test_a_notice_queued_when_the_server_drains_is_applied(tier, engine):
    """A release already in flight when the stop came still frees its pins."""
    scheduler = engine()
    store(scheduler, "r1", [0])
    committed = commit(scheduler, "r2", [0])
    assert committed is not None
    tier.stop_serving()
    scheduler.send(Release(call_id=committed.call_id))
    time.sleep(0.1)  # let the notice reach the server's socket
    tier.server.drain()
    assert tier.server.pool.clients["engine-a"].commits == {}
    check(tier.server.pool)


def test_a_message_with_a_malformed_envelope_is_dropped(engine):
    scheduler = engine()
    scheduler.send_frames([b"no delimiter"])
    assert lookup(scheduler, "r1", 0) == "miss"


def test_a_request_the_server_fails_to_serve_is_refused(tier, engine, monkeypatch):
    scheduler = engine()

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(tier.server.pool, "lookup", fail)
    reply = scheduler.call(Lookup, req_id="r1", key=key(0))
    assert isinstance(reply, Refused)
    # The server goes on serving.
    monkeypatch.undo()
    assert isinstance(scheduler.call(Lookup, req_id="r2", key=key(0)), LookupOk)


def test_a_commit_whose_lease_ends_is_reclaimed_over_the_socket(tier, engine, server_clock):
    """The sweep's Reclaim reaches the engine's own connection, naming the commit's
    call id, so the client can answer it."""
    process = engine()
    store(process, "r1", [0])
    reply = commit(process, "r2", [0])
    assert reply is not None

    # Time moves past the lease and well short of the transfer timeout, so only the
    # lease has ended: the sweep starts a Reclaim and frees nothing.
    server_clock.advance(tier.server.config.lease_seconds + 1)
    barrier(process)

    assert len(process.reclaims) == 1, "one Reclaim, for the commit"
    assert process.reclaims[0].call_id == reply.call_id, "it names the CommitHits it asks about"


def test_a_scheduler_attaching_again_under_its_id_starts_a_new_session(tier, engine):
    """The new session numbers its calls from the start, so its call ids would
    collide with the earlier session's records. Those are held as a departed
    client's instead, still pinning their chunks, and the new session starts empty."""
    first = engine()
    store(first, "r1", [0])
    earlier = commit(first, "r2", [0])
    assert earlier is not None

    second = engine()  # the same engine id, from a restarted scheduler
    # Its numbering starts over, so it reaches the earlier commit's call id.
    later = second.request(CommitHits(call_id=earlier.call_id, req_id="r2", keys=[key(0)]))
    assert isinstance(later, Committed)
    barrier(second)

    pool = tier.server.pool
    [departed] = pool.departed
    assert list(departed.commits) == [earlier.call_id], "the earlier commit is held, not overwritten"
    assert list(pool.clients["engine-a"].commits) == [later.call_id]
    check(pool)


def test_a_sweep_that_fails_does_not_stop_the_server(tier, engine, server_clock, monkeypatch):
    scheduler = engine()

    def fail(now):
        raise RuntimeError("boom")

    monkeypatch.setattr(tier.server.pool, "sweep", fail)
    server_clock.advance(tier.server.config.lease_seconds)
    assert lookup(scheduler, "r1", 0) == "miss", "the server goes on serving"


def test_a_draining_server_answers_attach_with_draining(tier, engine_process):
    """A server that is stopping takes no new attachments, so a client does not
    attach to a server that is about to go away."""
    tier.stop_serving()
    process = engine_process()
    process.send(process.attach_message("engine-a", rank=None))
    time.sleep(0.1)  # let the attach reach the server's socket
    tier.server.drain()
    reply = process.receive()
    while isinstance(reply, Probe):
        reply = process.receive()
    assert reply == Draining(call_id=1)
    assert "engine-a" not in tier.server.pool.clients
