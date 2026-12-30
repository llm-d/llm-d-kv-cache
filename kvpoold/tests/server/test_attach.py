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


"""Attach: every process that sends the pool's chunk size gets the server's region."""

import pytest

from kvpoold.api.v1 import AttachOk, Lookup, Refused, UnknownClient

from .fake_engine import KV_BYTES_PER_CHUNK, key
from .helpers import lookup, store


@pytest.mark.parametrize("rank", [0, None])
def test_an_attach_gets_the_servers_region(tier, engine_process, rank):
    reply = engine_process().attach("engine-a", rank)
    assert isinstance(reply, AttachOk)
    assert reply.region == tier.server.region


@pytest.mark.parametrize("rank", [0, None])
def test_an_attach_of_another_chunk_size_is_refused(tier, engine_process, rank):
    other = engine_process().attach("engine-a", rank, kv_bytes_per_chunk=KV_BYTES_PER_CHUNK // 2)
    assert isinstance(other, Refused)
    assert f"{KV_BYTES_PER_CHUNK // 2} bytes" in other.reason
    assert f"{KV_BYTES_PER_CHUNK} bytes" in other.reason

    # The pool keeps its layout.
    accepted = engine_process().attach("engine-a", rank)
    assert isinstance(accepted, AttachOk)
    assert accepted.region == tier.server.region


def test_other_processes_get_the_same_region(engine_process):
    first = engine_process().attach("engine-a", rank=0)
    second = engine_process().attach("engine-a", rank=1)
    other_engine = engine_process().attach("engine-b", rank=0)

    assert first.region == second.region == other_engine.region


def test_an_attach_of_another_protocol_version_is_refused(engine_process):
    assert isinstance(engine_process().attach("engine-a", rank=0, version=999), Refused)


def test_a_scheduler_attaches_before_its_workers(tier, engine_process):
    scheduler = engine_process().attach("engine-a", rank=None)
    assert isinstance(scheduler, AttachOk)
    assert scheduler.region == tier.server.region


def test_a_scheduler_after_its_workers_gets_the_region(engine_process):
    worker = engine_process().attach("engine-a", rank=0)
    scheduler = engine_process().attach("engine-a", rank=None)
    assert isinstance(scheduler, AttachOk)
    assert scheduler.region == worker.region


def test_a_scheduler_that_attaches_again_keeps_its_engines_chunks(engine, engine_process):
    store(engine(), "r1", [0])
    again = engine_process()
    assert isinstance(again.attach("engine-a", rank=None), AttachOk)
    assert lookup(again, "r2", 0) == "hit"


def test_the_server_records_the_schedulers_session(tier, engine_process):
    process = engine_process()
    assert isinstance(process.attach("engine-a", rank=None), AttachOk)
    assert tier.server.pool.clients["engine-a"].session_id == process.session_id


def test_a_new_session_under_the_same_id_is_recorded(tier, engine_process):
    engine_process().attach("engine-a", rank=None)
    second = engine_process()
    second.attach("engine-a", rank=None)
    assert tier.server.pool.clients["engine-a"].session_id == second.session_id


def test_a_request_from_a_process_that_has_not_attached_gets_unknown_client(engine_process):
    process = engine_process()
    call_id = process.next_call_id()
    reply = process.request(Lookup(call_id=call_id, req_id="req-1", key=key(0)))
    assert isinstance(reply, UnknownClient)
    assert reply.call_id == call_id
