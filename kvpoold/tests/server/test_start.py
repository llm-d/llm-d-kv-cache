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

"""Start: a server starts with no region and removes the files of an earlier one."""

import os

from kvpoold.api.v1 import AttachOk, Refused
from kvpoold.server.region import REGION_FILE_NAME

from .helpers import lookup, store


def test_a_new_server_removes_the_region_files_an_earlier_one_left(tier, start_tier, engine_process):
    region = engine_process().attach("engine-a", rank=0).region
    tier.stop()
    assert all(os.path.exists(path) for path, _, _ in region.segments)

    start_tier()
    assert not any(os.path.exists(path) for path, _, _ in region.segments)


def test_a_new_server_starts_a_new_region_and_an_empty_pool(tier, start_tier, engine, engine_process):
    store(engine(), "r1", [0])
    region = engine_process().attach("engine-z", rank=0).region
    tier.stop()

    start_tier()
    scheduler = engine()
    replaced = engine_process().attach("engine-z", rank=0)
    assert isinstance(replaced, AttachOk)
    assert replaced.region.region_id != region.region_id
    assert lookup(scheduler, "r2", 0) == "miss"


def test_a_scheduler_is_refused_by_a_new_server_until_a_worker_attaches(tier, start_tier, engine, engine_process):
    engine()
    tier.stop()

    start_tier()
    assert isinstance(engine_process().attach("engine-a", rank=None), Refused)


def test_region_files_in_the_directory_are_removed_at_start(start_tier, tmp_path):
    stray = tmp_path / REGION_FILE_NAME
    stray.write_bytes(b"left by an earlier server")
    stray_segment = tmp_path / f"{REGION_FILE_NAME}.1"
    stray_segment.write_bytes(b"left by an earlier server")
    other = tmp_path / "other-file"
    other.write_bytes(b"not the region's")
    start_tier()
    assert not stray.exists()
    assert not stray_segment.exists()
    assert other.exists()
