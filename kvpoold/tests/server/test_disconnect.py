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

"""Disconnect detection: the server probes each attached scheduler once per sweep,
and moves an engine to ``departed`` after ``PROBES_MISSED_LIMIT`` failed probes in a
row."""

import time

import zmq

from kvpoold.api.v1 import Leave, Lookup, LookupOk
from kvpoold.server.app import PROBES_MISSED_LIMIT

from .fake_engine import FakeEngineProcess, key
from .helpers import barrier, commit, store
from .invariants import check, stats


def sweep(tier, server_clock, witness: FakeEngineProcess) -> None:
    """Move the clock one sweep interval on, and return once the server has swept:
    it sweeps before it handles the witness's message."""
    server_clock.advance(tier.server._sweep_interval)
    barrier(witness)


def wait_until_gone(tier, process: FakeEngineProcess) -> None:
    """Close the process's connection, and wait until the server's ROUTER has
    dropped its routing id."""
    process.close()
    time.sleep(0.2)


def test_a_closed_scheduler_moves_to_departed_after_the_limit(tier, engine, server_clock):
    a = engine("engine-a")
    witness = engine("engine-b")
    store(a, "r1", [0])
    assert commit(a, "r2", [0]) is not None
    wait_until_gone(tier, a)

    for _ in range(PROBES_MISSED_LIMIT - 1):
        sweep(tier, server_clock, witness)
    assert "engine-a" in tier.server.pool.clients, "not before the limit"

    sweep(tier, server_clock, witness)
    pool = tier.server.pool
    assert "engine-a" not in pool.clients
    [departed] = pool.departed
    assert departed.client_id == "engine-a"
    assert stats(pool, departed)["num_pinned_chunks"] == 1, "its pins are held, not freed"
    check(pool)


def test_a_message_resets_the_miss_count(tier, engine):
    a = engine("engine-a")
    barrier(a)
    tier.server.pool.clients["engine-a"].probes_missed = PROBES_MISSED_LIMIT - 1
    barrier(a)
    assert tier.server.pool.clients["engine-a"].probes_missed == 0


class _QueueFull:
    """The server's ROUTER, except that every probe fails with ``EAGAIN``, as when
    the peer's queue is full."""

    def __init__(self, router) -> None:
        self._router = router

    def send_multipart(self, frames, *args, **kwargs):
        if b"Probe" in frames[-1]:
            raise zmq.Again()
        return self._router.send_multipart(frames, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._router, name)


def test_a_full_queue_is_not_a_miss(tier, engine, server_clock):
    engine("engine-a")
    # Another engine starts the sweeps, since a message from engine-a would reset
    # its count anyway.
    witness = engine("engine-b")
    tier.server._router = _QueueFull(tier.server._router)
    for _ in range(PROBES_MISSED_LIMIT + 1):
        sweep(tier, server_clock, witness)
    assert "engine-a" in tier.server.pool.clients
    assert tier.server.pool.clients["engine-a"].probes_missed == 0


def test_a_scheduler_that_reconnects_within_the_limit_keeps_its_engine(tier, engine, server_clock):
    a = engine("engine-a")
    witness = engine("engine-b")
    wait_until_gone(tier, a)
    sweep(tier, server_clock, witness)

    again = FakeEngineProcess(tier.address, session_id=a.session_id)
    try:
        reply = again.call(Lookup, req_id="r1", key=key(0))
        assert isinstance(reply, LookupOk), "the server still knows the session"
        for _ in range(PROBES_MISSED_LIMIT):
            sweep(tier, server_clock, witness)
        assert "engine-a" in tier.server.pool.clients
        assert tier.server.pool.departed == []
    finally:
        again.close()


def test_a_scheduler_that_left_is_not_probed_or_departed(tier, engine, server_clock):
    a = engine("engine-a")
    witness = engine("engine-b")
    a.send(Leave())
    barrier(witness)
    wait_until_gone(tier, a)
    for _ in range(PROBES_MISSED_LIMIT + 1):
        sweep(tier, server_clock, witness)
    assert "engine-a" not in tier.server.pool.clients
    assert tier.server.pool.departed == []
