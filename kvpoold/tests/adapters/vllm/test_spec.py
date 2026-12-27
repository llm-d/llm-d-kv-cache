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

"""KVPooldOffloadingSpec against a running pool server."""

import os

import pytest
from vllm.v1.kv_offload.base import TransferResult
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

from kvpoold.adapters.vllm.spec import DetachedLoadSpec, DisabledWorker, KVPooldOffloadingSpec, KVPooldWorker

from .conftest import KV_BYTES_PER_BLOCK, POOL_CHUNKS, kv_caches, offloading_config


def attach(spec: KVPooldOffloadingSpec, rank: int | None = 0):
    client = spec.make_client()
    try:
        return client.attach(rank)
    finally:
        client.close()


# --- create_worker ------------------------------------------------------------


def test_a_worker_maps_the_servers_region_and_runs_vllms_worker_on_it(make_spec):
    spec = make_spec()
    worker = spec.create_worker(kv_caches())
    try:
        assert isinstance(worker, KVPooldWorker)
        assert isinstance(worker._inner, CPUOffloadingWorker)
        region = worker._inner._mmap_region
        assert region.num_chunks == POOL_CHUNKS
        # The server created the files; the worker only joined them.
        assert not region._creator
        # Nothing is set up in the background, so the engine may offload at once.
        assert worker.is_ready()
    finally:
        worker.shutdown()


def test_the_engine_offloads_only_once_every_worker_is_ready(make_spec):
    # Under async_init, vLLM's connector serves without offloading until every
    # worker reports ready, which a worker without the pool never does.
    assert make_spec().async_init


def test_a_worker_that_cannot_reach_the_server_serves_without_the_pool(tmp_path):
    config = offloading_config(kvpoold_address=f"ipc://{tmp_path}/no-server.sock", attach_timeout_ms=10)
    spec = KVPooldOffloadingSpec(config)
    assert isinstance(spec.create_worker(kv_caches()), DisabledWorker)


def test_a_worker_whose_region_files_are_missing_serves_without_the_pool(make_spec):
    spec = make_spec()
    descriptor = attach(spec)
    for path, _, _ in descriptor.segments:
        os.unlink(path)

    assert isinstance(spec.create_worker(kv_caches()), DisabledWorker)
    # A worker never creates the region itself.
    assert not any(os.path.exists(path) for path, _, _ in descriptor.segments)


def test_a_worker_that_created_the_region_after_its_files_vanished_removes_it(make_spec, monkeypatch):
    spec = make_spec()
    descriptor = attach(spec)
    # The files pass the size check, then vanish before SharedOffloadRegion opens them.
    original_init = SharedOffloadRegion.__init__

    def init_after_the_files_vanished(self, *args, **kwargs):
        for path, _, _ in descriptor.segments:
            os.unlink(path)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(SharedOffloadRegion, "__init__", init_after_the_files_vanished)

    assert isinstance(spec.create_worker(kv_caches()), DisabledWorker)
    assert not any(os.path.exists(path) for path, _, _ in descriptor.segments)


def test_a_worker_whose_region_file_has_the_wrong_size_serves_without_the_pool(make_spec, monkeypatch):
    spec = make_spec()
    path, _, length = attach(spec).segments[0]
    os.truncate(path, length // 2)

    mapped = []
    monkeypatch.setattr(SharedOffloadRegion, "__init__", lambda self, *args, **kwargs: mapped.append(True))

    assert isinstance(spec.create_worker(kv_caches()), DisabledWorker)
    # Refused before mapping: a copy into the missing half would kill the process with SIGBUS.
    assert not mapped


def test_a_canonical_layout_without_a_mapping_for_every_layer_fails_loudly(make_spec):
    spec = make_spec(canonical_layout=True)
    with pytest.raises(RuntimeError, match="could not be certified"):
        spec.create_worker(kv_caches())


# --- The disabled worker --------------------------------------------------------


def test_the_disabled_worker_accepts_every_job_and_reports_it_failed():
    worker = DisabledWorker()
    assert worker.submit_store(1, None, None)
    assert worker.submit_load(2, None, None)
    worker.wait({1})

    assert sorted((r.job_id, r.success) for r in worker.get_finished()) == [(1, False), (2, False)]
    assert worker.get_finished() == []


def test_the_disabled_worker_never_reports_ready():
    assert not DisabledWorker().is_ready()


# --- The pool worker ------------------------------------------------------------


class FakeWorker(DisabledWorker):
    """Records the calls it gets, and reports each submitted job succeeded."""

    def __init__(self) -> None:
        super().__init__()
        self.loads: list[int] = []
        self.waited: list[set[int]] = []

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False):
        self.loads.append(job_id)
        return super().submit_load(job_id, src_spec, device_ptrs, expedited)

    def get_finished(self):
        return [TransferResult(job_id=r.job_id, success=True) for r in super().get_finished()]

    def wait(self, job_ids):
        self.waited.append(job_ids)


def test_the_pool_worker_fails_a_detached_load_without_copying_it():
    inner = FakeWorker()
    worker = KVPooldWorker(inner)
    assert worker.submit_load(1, DetachedLoadSpec(), None)
    assert worker.submit_load(2, CPULoadStoreSpec([0]), None)
    worker.wait({1, 2})

    assert inner.loads == [2]
    assert inner.waited == [{2}]
    assert sorted((r.job_id, r.success) for r in worker.get_finished()) == [(1, False), (2, True)]
    assert worker.get_finished() == []


# --- attach ---------------------------------------------------------------------


def test_the_scheduler_attaches_after_its_workers_and_gets_the_same_region(make_spec):
    spec = make_spec()
    worker_region = attach(spec, rank=0)
    assert attach(spec, rank=None) == worker_region


def test_a_scheduler_attaches_before_its_workers(make_spec, running_tier):
    assert attach(make_spec(), rank=None) == running_tier.server.region


def test_a_worker_of_another_chunk_size_serves_without_the_pool(make_spec):
    assert attach(make_spec(kv_bytes_per_block=2 * KV_BYTES_PER_BLOCK), rank=0) is None


def test_the_client_sends_the_specs_chunk_size(make_spec):
    spec = make_spec()
    client = spec.make_client()
    try:
        assert client.kv_bytes_per_chunk == spec.kv_bytes_per_chunk == KV_BYTES_PER_BLOCK
    finally:
        client.close()


def test_the_client_id_is_vllms_engine_id(make_spec):
    client = make_spec(engine_id="engine-7").make_client()
    try:
        assert client.client_id == "engine-7"
    finally:
        client.close()
