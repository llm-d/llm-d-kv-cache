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

"""``KVPooldOffloadingSpec``: vLLM's CPU offloading on the node's shared pool.

vLLM builds one instance in the scheduler process and one in each GPU worker.
The pool server owns the pool:

- ``create_worker()``, in each GPU worker, attaches to the server, maps the
  region it describes, and builds vLLM's stock ``CPUOffloadingWorker`` on it,
  inside a ``KVPooldWorker`` that fails the loads the manager could not serve.
- ``get_manager()``, in the scheduler, returns ``KVPooldOffloadingManager``,
  which attaches and sends every manager call to the server.

Both talk to the server through a ``KVPooldClient`` from ``make_client()``. A worker
that the server refuses, or that cannot reach the server or map its region,
serves without the pool.
"""

import os
from dataclasses import dataclass, replace

from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingManager,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.shared_offload_region import REGION_SEGMENTS, SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from kvpoold.api.v1 import ShmFileRegion
from kvpoold.client import KVPooldClient
from kvpoold.client.client import DEFAULT_ATTACH_TIMEOUT_MS, DEFAULT_CALL_TIMEOUT_MS, warn_without_pool


class KVPooldOffloadingSpec(CPUOffloadingSpec):
    # The spec validates the canonical layout below, so vLLM accepts it with one.
    supports_canonical_layout = True
    # CPUOffloadingSpec does not validate the canonical layout, and
    # TieringOffloadingSpec's check reads only self.config, so it runs as is on
    # this spec. It records self.all_layers_portable.
    _validate_canonical_refs = TieringOffloadingSpec._validate_canonical_refs

    def __init__(self, config: OffloadingConfig) -> None:
        # CPUOffloadingSpec raises unless cpu_bytes_to_use is set, and derives only
        # num_chunks from it. The server sets this pool's chunk count, so a one-byte
        # placeholder passes the check, and the num_chunks it yields (0) is unused:
        # the chunk count comes from the server's attach reply.
        super().__init__(replace(config, extra_config={**config.extra_config, "cpu_bytes_to_use": 1}))
        self.kvpoold_address: str = self.extra_config["kvpoold_address"]
        self._attach_timeout_ms = int(self.extra_config.get("attach_timeout_ms", DEFAULT_ATTACH_TIMEOUT_MS))
        self._call_timeout_ms = int(self.extra_config.get("call_timeout_ms", DEFAULT_CALL_TIMEOUT_MS))
        # vLLM's connector then serves without offloading until every GPU worker
        # reports ready, so an engine with a worker that serves without the pool
        # never looks up, loads or stores. CPUOffloadingSpec clears it on platforms
        # that cannot pin the region in the background, but the workers here pin
        # nothing in the background (no defer_host_setup) and are ready once built.
        self.async_init = True

    def make_client(self) -> KVPooldClient:
        """A client of the pool server for this engine, not yet attached."""
        return KVPooldClient(
            self.kvpoold_address,
            self.config.engine_id,
            self.kv_bytes_per_chunk,
            attach_timeout_ms=self._attach_timeout_ms,
            call_timeout_ms=self._call_timeout_ms,
        )

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            # Imported here: only the scheduler process builds a manager.
            from kvpoold.adapters.vllm.manager import KVPooldOffloadingManager

            self._manager = KVPooldOffloadingManager(self)
        return self._manager

    def create_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self.config.canonical_layout:
            self._validate_canonical_refs(kv_caches)

        client = self.make_client()
        try:
            descriptor = client.attach(rank=self.config.parallel.rank)
        finally:
            client.close()
        if descriptor is None:
            return DisabledWorker()

        region = self._map(descriptor)
        if region is None:
            return DisabledWorker()
        try:
            worker = CPUOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=descriptor.num_chunks,
                mmap_region=region,
                canonical_layout=self.config.canonical_layout,
                runtime=self._runtime,
            )
        except Exception:
            region.cleanup()
            raise
        return KVPooldWorker(worker)

    def _map(self, descriptor: ShmFileRegion) -> SharedOffloadRegion | None:
        """Map the region's files, or return None when they cannot be mapped."""
        # SharedOffloadRegion checks only the first file's size, and a copy into
        # a page past the end of a file kills the process with SIGBUS.
        for path, _, length in descriptor.segments:
            try:
                size = os.stat(path).st_size
            except FileNotFoundError:
                warn_without_pool(f"the region's file {path} is missing")
                return None
            if size != length:
                warn_without_pool(f"the region's file {path} has {size} bytes, not {length}")
                return None

        try:
            region = SharedOffloadRegion(
                engine_id="",  # unused: mmap_path names the files
                num_chunks=descriptor.num_chunks,
                rank=0 if self.replicated_layout else self.config.parallel.rank,
                kv_bytes_per_chunk=descriptor.kv_bytes_per_chunk,
                cpu_page_size=self.cpu_page_size_per_worker,
                num_segments=REGION_SEGMENTS,
                mmap_path=descriptor.segments[0][0],
                populate=False,  # the server has pre-faulted every page
                # The device runtime pins the mapping for the GPU's copies, and
                # unpins it at cleanup.
                registrar=self._runtime,
            )
        except Exception as e:
            warn_without_pool(f"the region could not be mapped: {e}")
            return None

        # SharedOffloadRegion has no public accessor for this.
        if region._creator:
            # The files vanished after the size check, so this process created
            # new, empty ones; cleanup() removes them.
            region.cleanup()
            warn_without_pool("the region's files disappeared while they were being mapped")
            return None
        return region


@dataclass
class DetachedLoadSpec(LoadStoreSpec):
    """A load the manager could not serve: its engine detached from the server
    after the commit, so the chunks may hold other KV by now. ``KVPooldWorker`` fails
    it without copying."""


class KVPooldWorker(OffloadingWorker):
    """vLLM's ``CPUOffloadingWorker`` on the pool's region, which fails each load
    of a ``DetachedLoadSpec`` instead of copying it.

    vLLM asserts that every submission is accepted, so such a load is accepted and
    reported failed by the next ``get_finished()``. For an async load, vLLM then
    applies its ``kv_load_failure_policy`` to the request. A sync load (one within
    ``sync_load_budget_bytes``) cannot fail: vLLM's worker raises, and the engine
    stops.
    """

    def __init__(self, inner: CPUOffloadingWorker) -> None:
        self._inner = inner
        self._failed_loads: list[int] = []

    def submit_store(self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec) -> bool:
        return self._inner.submit_store(job_id, device_ptrs, dst_spec)

    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, device_ptrs: DevicePointers, expedited: bool = False
    ) -> bool:
        if isinstance(src_spec, DetachedLoadSpec):
            self._failed_loads.append(job_id)
            return True
        return self._inner.submit_load(job_id, src_spec, device_ptrs, expedited)

    def get_finished(self) -> list[TransferResult]:
        failed, self._failed_loads = self._failed_loads, []
        return self._inner.get_finished() + [TransferResult(job_id=job_id, success=False) for job_id in failed]

    def wait(self, job_ids: set[int]) -> None:
        # A failed load is never in flight. As with vLLM's own worker, the jobs
        # waited for are still reported by get_finished().
        self._inner.wait(job_ids.difference(self._failed_loads))

    def make_compute_wait(self, job_ids: set[int]) -> None:
        self._inner.make_compute_wait(job_ids.difference(self._failed_loads))

    def start_deferred_setup(self) -> None:
        self._inner.start_deferred_setup()

    def is_ready(self) -> bool:
        return self._inner.is_ready()

    def shutdown(self) -> None:
        self._inner.shutdown()


class DisabledWorker(OffloadingWorker):
    """The worker of a process that serves without the pool.

    It never reports ready, so the engine serves without offloading (see
    ``KVPooldOffloadingSpec.async_init``) and submits no job to it. vLLM asserts
    that every submission is accepted, so a job is still accepted and then
    reported failed.
    """

    def __init__(self) -> None:
        self._submitted: list[int] = []

    def submit_store(self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec) -> bool:
        self._submitted.append(job_id)
        return True

    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, device_ptrs: DevicePointers, expedited: bool = False
    ) -> bool:
        self._submitted.append(job_id)
        return True

    def get_finished(self) -> list[TransferResult]:
        submitted, self._submitted = self._submitted, []
        return [TransferResult(job_id=job_id, success=False) for job_id in submitted]

    def wait(self, job_ids: set[int]) -> None:
        # Nothing is ever in flight. As with vLLM's own worker, the jobs waited
        # for are still reported by get_finished().
        pass

    def make_compute_wait(self, job_ids: set[int]) -> None:
        # Nothing is ever copied, so the compute work has nothing to wait for.
        pass

    def is_ready(self) -> bool:
        return False
