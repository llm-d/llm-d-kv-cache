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

import pytest

from kvpoold.server.config import ServerConfig

from ..serving import RunningTier
from .fake_engine import KV_BYTES_PER_CHUNK, FakeEngineProcess
from .helpers import Clock, attach_scheduler

POOL_CHUNKS = 8


def server_config(region_dir, **fields) -> ServerConfig:
    """The config of a pool server of ``POOL_CHUNKS`` chunks in ``region_dir``; ``fields`` override it."""
    defaults = dict(
        address=f"ipc://{region_dir}/tier.sock",
        region_dir=str(region_dir),
        pool_bytes=POOL_CHUNKS * KV_BYTES_PER_CHUNK,
        kv_bytes_per_chunk=KV_BYTES_PER_CHUNK,
    )
    return ServerConfig(**{**defaults, **fields})


@pytest.fixture
def server_clock() -> Clock:
    """The time every server this test starts reads. A test moves it to reach a lease
    or a transfer timeout without touching the running server's state."""
    return Clock()


@pytest.fixture
def start_tier(tmp_path, server_clock):
    """Starts pool servers on one region directory, stopped after the test. Each reads
    ``clock``, so a test controls time from outside the server's own thread."""
    started: list[RunningTier] = []

    def start(**fields) -> RunningTier:
        tier = RunningTier(server_config(tmp_path, **fields), server_clock)
        started.append(tier)
        return tier

    yield start
    for tier in started:
        tier.stop()


@pytest.fixture
def tier(start_tier) -> RunningTier:
    return start_tier()


@pytest.fixture
def processes():
    """Makes fake engine processes connected to an address, closed after the test.
    They reach whichever instance is bound to the address."""
    made: list[FakeEngineProcess] = []

    def make(address: str) -> FakeEngineProcess:
        made.append(FakeEngineProcess(address))
        return made[-1]

    yield make
    for process in made:
        process.close()


@pytest.fixture
def engine_process(tier, processes):
    """Makes fake engine processes connected to the server's address."""
    return lambda: processes(tier.address)


@pytest.fixture
def engine(tier, processes):
    """Attaches an engine's GPU worker and then its scheduler; returns the
    scheduler's process."""

    def attach(client_id: str = "engine-a") -> FakeEngineProcess:
        return attach_scheduler(processes, tier.address, client_id, with_worker=True)

    return attach
