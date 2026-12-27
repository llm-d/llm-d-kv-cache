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

"""A pool server serving in a thread, and specs aimed at it."""

from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime

from kvpoold.adapters.vllm.manager import KVPooldOffloadingManager
from kvpoold.adapters.vllm.spec import KVPooldOffloadingSpec
from kvpoold.api.v1 import Lookup

from ...server.conftest import server_config
from ...server.helpers import BARRIER_KEY
from ...server.invariants import stats
from ...serving import RunningTier

KV_BYTES_PER_BLOCK = 4096
"""One worker's KV bytes per block; with TP 1 and one block per chunk, also the chunk size."""
POOL_CHUNKS = 8


def offloading_config(
    *,
    kvpoold_address: str,
    engine_id: str = "engine-a",
    model_name: str = "model-a",
    tp_size: int = 1,
    is_parallelism_agnostic: bool = True,
    kv_bytes_per_block: int = KV_BYTES_PER_BLOCK,
    canonical_layout: bool = False,
    attach_timeout_ms: int = 5_000,
) -> OffloadingConfig:
    """The ``OffloadingConfig`` vLLM's connector builds for a small engine."""
    return OffloadingConfig(
        groups=(OffloadingGroupConfig(tokens_per_block=16, layer_names=("layer-0", "layer-1"), group_id=0),),
        worker_kv_bytes_per_block=kv_bytes_per_block,
        enable_kv_cache_events=False,
        extra_config={
            "kvpoold_address": kvpoold_address,
            "attach_timeout_ms": attach_timeout_ms,
        },
        engine_id=engine_id,
        model=OffloadingModelConfig(name=model_name, dtype="float16", max_model_len=512),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=tp_size,
            local_world_size=tp_size,
            tp_size=tp_size,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=is_parallelism_agnostic,
        ),
        canonical_layout=canonical_layout,
        kv_cache_layout="LBNHC" if canonical_layout else None,
    )


def kv_caches(page_size_bytes: int = KV_BYTES_PER_BLOCK) -> CanonicalKVCaches:
    """One KV cache tensor in one group, as vLLM canonicalizes a worker's caches."""
    tensor = torch.zeros((POOL_CHUNKS, page_size_bytes), dtype=torch.int8)
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor, page_size_bytes)],
        group_data_refs=[[CanonicalKVCacheRef(0, page_size_bytes)]],
    )


@pytest.fixture(autouse=True)
def mock_device_runtime(monkeypatch):
    """Mock vLLM's device runtime, as vLLM's own tests do, so the tests need no accelerator."""
    monkeypatch.setattr("vllm.v1.kv_offload.cpu.spec.get_device_runtime", lambda: MagicMock(spec=DeviceRuntime))


@pytest.fixture
def running_tier(tmp_path):
    """A pool server with a pool of ``POOL_CHUNKS`` chunks, serving in a thread."""
    tier = RunningTier(
        server_config(tmp_path, pool_bytes=POOL_CHUNKS * KV_BYTES_PER_BLOCK, kv_bytes_per_chunk=KV_BYTES_PER_BLOCK)
    )
    yield tier
    tier.stop()


@pytest.fixture
def tier(running_tier) -> str:
    """The running server's address."""
    return running_tier.address


@pytest.fixture
def read_stats(running_tier):
    """Reads the pool's counters and an engine's pins and writes from the server's
    records, once the server has handled everything the engine's manager sent."""

    def read(manager: KVPooldOffloadingManager) -> dict[str, int]:
        # A reply on the manager's socket means the server handled the earlier notices.
        barrier(manager)
        pool = running_tier.server.pool
        return stats(pool, pool.clients[manager.client.client_id])

    return read


def barrier(manager: KVPooldOffloadingManager) -> None:
    """Return once the server has handled everything the manager sent before: a
    request on the manager's socket, and its reply. A lookup reads and pins nothing."""
    assert manager.client._session.call(Lookup, timeout_ms=5000, req_id="barrier", key=BARRIER_KEY)[1] is not None


@pytest.fixture
def make_spec(tier):
    """Builds specs aimed at the running server."""

    def make(**overrides) -> KVPooldOffloadingSpec:
        return KVPooldOffloadingSpec(offloading_config(kvpoold_address=tier, **overrides))

    return make


@pytest.fixture
def engine(make_spec):
    """Starts an engine as vLLM does, its worker before its scheduler; returns its manager."""
    started = []

    def start(engine_id: str = "engine-a", **overrides) -> KVPooldOffloadingManager:
        spec = make_spec(engine_id=engine_id, **overrides)
        started.append(spec.create_worker(kv_caches()))
        manager = spec.get_manager()
        started.append(manager)
        return manager

    yield start
    for started_object in reversed(started):
        started_object.shutdown()
