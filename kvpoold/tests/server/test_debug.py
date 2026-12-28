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


"""The server's debug dump."""

import json
import logging

from .conftest import POOL_CHUNKS
from .helpers import barrier, commit, store


def test_debug_state_shows_the_pool_and_each_engines_records(tier, engine):
    scheduler = engine()
    store(scheduler, "r1", [0, 1])
    committed = commit(scheduler, "r2", [0])
    assert committed is not None
    barrier(scheduler)

    state = tier.server.debug_state()
    assert state["pool"]["chunks"] == POOL_CHUNKS
    assert state["pool"]["used"] == 2
    assert state["pool"]["free"] == POOL_CHUNKS - 2
    client = state["clients"]["engine-a"]
    assert client["connected"] is True
    assert client["commits"][str(committed.call_id)]["keys"] == 1
    assert client["commits"][str(committed.call_id)]["reclaimed"] is False
    assert client["stores"] == {}
    assert state["counters"]["attaches"] == 2  # the worker, then the scheduler
    assert state["departed"] == []
    json.dumps(state)  # the dump is logged as JSON


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_a_requested_dump_is_logged_once_as_json(tier, engine):
    scheduler = engine()
    # A handler on the server's own logger, which sees its records however
    # other tests have configured propagation and levels.
    log = logging.getLogger("kvpoold.server.app")
    handler, level = _Lines(), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        tier.server.request_dump()
        barrier(scheduler)
        barrier(scheduler)
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    lines = [line for line in handler.lines if line.startswith("kvpoold-debug ")]
    assert len(lines) == 1
    assert "engine-a" in json.loads(lines[0].removeprefix("kvpoold-debug "))["clients"]
