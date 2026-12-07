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


"""Start: a server removes the files of an earlier region, then creates and
pre-faults its own before it serves."""

import contextlib
import mmap
import os
import stat

import pytest

from kvpoold.api.v1 import ShmFileRegion
from kvpoold.server.app import KVPooldServer
from kvpoold.server.region import REGION_FILE_NAME

from .conftest import POOL_CHUNKS, server_config
from .fake_engine import KV_BYTES_PER_CHUNK
from .helpers import lookup, store


def region_files(directory) -> list[str]:
    return sorted(name for name in os.listdir(directory) if name.startswith(REGION_FILE_NAME))


def test_a_server_creates_and_prefaults_its_region_at_start(tier):
    region = tier.server.region
    assert isinstance(region, ShmFileRegion)
    assert region.num_chunks == POOL_CHUNKS
    assert region.kv_bytes_per_chunk == KV_BYTES_PER_CHUNK
    assert sum(length for _, _, length in region.segments) == POOL_CHUNKS * KV_BYTES_PER_CHUNK
    for path, _, length in region.segments:
        info = os.stat(path)
        assert info.st_size == length
        assert info.st_blocks * 512 >= length  # pre-faulted
        assert stat.S_IMODE(info.st_mode) == 0o660


def test_the_pool_holds_whole_chunks_of_the_configured_size(start_tier):
    tier = start_tier(pool_bytes=POOL_CHUNKS * KV_BYTES_PER_CHUNK + 1, kv_bytes_per_chunk=KV_BYTES_PER_CHUNK // 2)
    assert tier.server.region.kv_bytes_per_chunk == KV_BYTES_PER_CHUNK // 2
    assert tier.server.region.num_chunks == 2 * POOL_CHUNKS


def test_the_region_stays_allocated_with_no_mapping_or_fd_held_by_the_server(tier):
    region = tier.server.region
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
        with open(path, "r+b") as f, mmap.mmap(f.fileno(), length) as m:
            m[length - 1] = 1
            assert m[length - 1] == 1


def test_a_new_server_replaces_the_region_an_earlier_one_left(tier, start_tier):
    region = tier.server.region
    path, _, length = region.segments[0]
    with open(path, "r+b") as f, mmap.mmap(f.fileno(), length) as m:
        m[0] = 1
    tier.stop()

    replaced = start_tier().server.region
    assert replaced.region_id != region.region_id
    assert [p for p, _, _ in replaced.segments] == [p for p, _, _ in region.segments]
    with open(path, "rb") as f:
        assert f.read(1) == b"\0"


def test_a_new_server_starts_an_empty_pool(tier, start_tier, engine):
    store(engine(), "r1", [0])
    tier.stop()

    start_tier()
    assert lookup(engine(), "r2", 0) == "miss"


def test_region_files_in_the_directory_are_removed_at_start(start_tier, tmp_path):
    stray = tmp_path / REGION_FILE_NAME
    stray.write_bytes(b"left by an earlier server")
    stray_segment = tmp_path / f"{REGION_FILE_NAME}.1"
    stray_segment.write_bytes(b"left by an earlier server")
    other = tmp_path / "other-file"
    other.write_bytes(b"not the region's")

    region = start_tier().server.region
    assert region_files(tmp_path) == sorted(os.path.basename(path) for path, _, _ in region.segments)
    assert stray.read_bytes()[:25] == bytes(25)
    assert other.exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"cache_policy": "no-such-policy"},
        {"kv_bytes_per_chunk": 0},
        {"kv_bytes_per_chunk": KV_BYTES_PER_CHUNK + 1},
        {"pool_bytes": KV_BYTES_PER_CHUNK - mmap.PAGESIZE},
    ],
    ids=["unknown cache policy", "zero chunk size", "chunk size not whole pages", "pool holds no chunk"],
)
def test_a_server_that_cannot_build_its_pool_fails_at_start_and_creates_no_region(tmp_path, fields):
    with pytest.raises(ValueError):
        KVPooldServer(server_config(tmp_path, **fields))
    assert region_files(tmp_path) == []


def test_a_server_whose_region_cannot_be_created_fails_at_start(tmp_path, monkeypatch):
    def no_room(*args, **kwargs):
        raise OSError("no room for the region")

    monkeypatch.setattr("kvpoold.server.app.create_region", no_room)
    with pytest.raises(OSError, match="no room for the region"):
        KVPooldServer(server_config(tmp_path))
