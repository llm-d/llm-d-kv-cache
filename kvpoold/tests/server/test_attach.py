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

"""Attach: the first worker creates the region; a scheduler attaches after a worker."""

import contextlib
import mmap
import os
import stat

import pytest

from kvpoold.api.v1 import AttachOk, Lookup, Refused, ShmFileRegion, UnknownClient
from kvpoold.server.region import REGION_FILE_NAME

from .conftest import POOL_CHUNKS
from .fake_engine import KV_BYTES_PER_CHUNK, key
from .helpers import lookup, store


def test_first_worker_attach_creates_the_region(engine_process):
    reply = engine_process().attach("engine-a", rank=0)

    assert isinstance(reply, AttachOk)
    region = reply.region
    assert isinstance(region, ShmFileRegion)
    assert region.num_chunks == POOL_CHUNKS
    assert region.kv_bytes_per_chunk == KV_BYTES_PER_CHUNK
    assert sum(length for _, _, length in region.segments) == POOL_CHUNKS * KV_BYTES_PER_CHUNK
    for path, _, length in region.segments:
        info = os.stat(path)
        assert info.st_size == length
        assert stat.S_IMODE(info.st_mode) == 0o660


def test_the_first_workers_chunk_size_sets_the_regions_chunk_size(engine_process):
    reply = engine_process().attach("engine-a", rank=0, kv_bytes_per_chunk=KV_BYTES_PER_CHUNK // 2)
    assert reply.region.kv_bytes_per_chunk == KV_BYTES_PER_CHUNK // 2
    assert reply.region.num_chunks == 2 * POOL_CHUNKS


@pytest.mark.parametrize("rank", [0, None])
def test_an_attach_of_another_chunk_size_is_refused(engine_process, rank):
    first = engine_process().attach("engine-a", rank=0)
    other = engine_process().attach("engine-b", rank, kv_bytes_per_chunk=KV_BYTES_PER_CHUNK // 2)
    assert isinstance(other, Refused)

    # The pool keeps the layout the first worker fixed.
    accepted = engine_process().attach("engine-b", rank)
    assert isinstance(accepted, AttachOk)
    assert accepted.region == first.region


def test_a_pool_that_holds_no_chunk_is_refused(engine_process):
    reply = engine_process().attach("engine-a", rank=0, kv_bytes_per_chunk=POOL_CHUNKS * KV_BYTES_PER_CHUNK + 1)
    assert isinstance(reply, Refused)
    # The pool does not exist, so a scheduler is refused too.
    assert isinstance(engine_process().attach("engine-a", rank=None), Refused)


def test_a_chunk_size_of_zero_is_refused(engine_process):
    assert isinstance(engine_process().attach("engine-a", rank=0, kv_bytes_per_chunk=0), Refused)


def test_a_cache_policy_that_cannot_start_refuses_the_attach_and_creates_nothing(engine_process, tmp_path, monkeypatch):
    def broken_pool(*args, **kwargs):
        raise RuntimeError("the cache policy cannot start")

    monkeypatch.setattr("kvpoold.server.app.Pool", broken_pool)
    reply = engine_process().attach("engine-a", rank=0)
    assert isinstance(reply, Refused)
    assert "the cache policy cannot start" in reply.reason
    assert not [name for name in os.listdir(tmp_path) if name.startswith(REGION_FILE_NAME)]

    # The server goes on serving, and the next first attach creates the pool.
    monkeypatch.undo()
    assert isinstance(engine_process().attach("engine-a", rank=0), AttachOk)


def test_the_region_stays_allocated_with_no_mapping_or_fd_held_by_the_tier(engine_process):
    region = engine_process().attach("engine-a@pod-a", rank=0).region
    paths = {path for path, _, _ in region.segments}

    with open("/proc/self/maps") as maps:
        mapped = [line for line in maps if line.split(maxsplit=5)[-1].strip() in paths]
    assert mapped == []
    open_fds = []
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(FileNotFoundError):
            if os.readlink(f"/proc/self/fd/{fd}") in paths:
                open_fds.append(fd)
    assert open_fds == []
    for path, _, length in region.segments:
        info = os.stat(path)
        assert info.st_size == length
        assert info.st_blocks * 512 >= length  # pre-faulted
        with open(path, "r+b") as f, mmap.mmap(f.fileno(), length) as m:
            m[length - 1] = 1
            assert m[length - 1] == 1


def test_other_processes_get_the_same_region(engine_process):
    first = engine_process().attach("engine-a", rank=0)
    second = engine_process().attach("engine-a", rank=1)
    other_engine = engine_process().attach("engine-b", rank=0)

    assert first.region == second.region == other_engine.region


def test_an_attach_of_another_protocol_version_is_refused(engine_process):
    assert isinstance(engine_process().attach("engine-a", rank=0, version=999), Refused)
    # It did not create the region.
    assert isinstance(engine_process().attach("engine-a", rank=None), Refused)


def test_a_scheduler_before_its_workers_is_refused(engine_process):
    reply = engine_process().attach("engine-a", rank=None)
    assert isinstance(reply, Refused)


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


def test_a_request_from_a_process_that_has_not_attached_gets_unknown_client(engine_process):
    process = engine_process()
    call_id = process.next_call_id()
    reply = process.request(Lookup(call_id=call_id, req_id="req-1", key=key(0)))
    assert isinstance(reply, UnknownClient)
    assert reply.call_id == call_id
