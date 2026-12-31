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

"""Restarts: a clean stop saves the snapshot beside the region, and the next
start restores the records and keeps the region. Any other start is empty, with
a new region."""

import os
import time

import msgspec
import pytest

from kvpoold.api.v1 import CompletedTransfer, PrepareStore, StoreSpec
from kvpoold.client import KVPooldClient
from kvpoold.server.pool import Pool
from kvpoold.server.region import REGION_FILE_NAME
from kvpoold.server.snapshot import SNAPSHOT_FILE_NAME, Snapshot, SnapshotNotRemoved

from .conftest import POOL_CHUNKS
from .fake_engine import KV_BYTES_PER_CHUNK, key
from .helpers import attach_scheduler, barrier, commit, lookup, store
from .invariants import check, stats


def region_mtimes(tier) -> list[int]:
    return [os.stat(path).st_mtime_ns for path, _, _ in tier.server.region.segments]


def test_a_clean_restart_keeps_the_region_id_and_its_bytes(start_tier, processes):
    tier = start_tier()
    engine = attach_scheduler(processes, tier.address, "engine-a", with_worker=True)
    store(engine, "r1", [0])
    region = tier.server.region
    mtimes = region_mtimes(tier)
    tier.stop()

    again = start_tier()
    assert again.server.region.region_id == region.region_id
    assert region_mtimes(again) == mtimes, "the files are kept, not recreated"


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_a_clean_restart_restores_the_chunks_and_their_chunk_ids(start_tier, processes, cache_policy):
    first = start_tier(cache_policy=cache_policy)
    scheduler = attach_scheduler(processes, first.address, "engine-a", with_worker=True)
    stored = store(scheduler, "r1", [0, 1])
    first.stop()

    again = start_tier(cache_policy=cache_policy)
    scheduler2 = attach_scheduler(processes, again.address, "engine-b", with_worker=True)
    assert lookup(scheduler2, "r2", 0) == "hit"
    committed = commit(scheduler2, "r2", [0, 1])
    assert committed is not None
    assert committed.chunk_ids == stored.chunk_ids


def test_restored_pins_and_writes_are_held_until_the_transfer_timeout(start_tier, processes, server_clock):
    tier = start_tier()
    scheduler = attach_scheduler(processes, tier.address, "engine-a", with_worker=True)
    store(scheduler, "r1", [0])
    assert commit(scheduler, "r2", [0]) is not None
    assert isinstance(
        scheduler.call(PrepareStore, req_id="r3", keys=[key(1)], positions=[None], trigger="on_compute"),
        StoreSpec,
    )
    barrier(scheduler)
    tier.stop()

    again = start_tier()
    observer = attach_scheduler(processes, again.address, "engine-b", with_worker=True)

    def held():
        barrier(observer)
        values = stats(again.server.pool, again.server.pool.clients["engine-b"])
        return values["num_pinned_chunks"], values["num_write_pending_chunks"]

    assert held() == (1, 1)
    check(again.server.pool)

    server_clock.advance(again.server.config.transfer_timeout_seconds - 1)
    assert held() == (1, 1), "a copy may still be running"

    server_clock.advance(1)
    assert held() == (0, 0), "freed at the transfer timeout"
    assert again.server.pool.departed == [], "a departed engine holding nothing is forgotten"
    check(again.server.pool)


def test_readable_chunks_are_hits_at_once_after_a_restart(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    tier.stop()

    again = start_tier()
    fresh = attach_scheduler(processes, again.address, "engine-b", with_worker=True)
    assert lookup(fresh, "r2", 0) == "hit"


def test_no_snapshot_starts_a_new_region_and_an_empty_pool(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()
    os.unlink(os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME))

    again = start_tier()
    assert again.server.region.region_id != region.region_id
    fresh = attach_scheduler(processes, again.address, "engine-b", with_worker=True)
    assert lookup(fresh, "r2", 0) == "miss"


def test_a_snapshot_that_does_not_decode_starts_a_new_region(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()
    with open(os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME), "wb") as f:
        f.write(b"\xc1 not a snapshot")

    again = start_tier()
    assert again.server.region.region_id != region.region_id


def test_a_changed_pool_starts_a_new_region(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    again = start_tier(pool_bytes=(POOL_CHUNKS + 1) * KV_BYTES_PER_CHUNK)
    assert again.server.region.region_id != region.region_id
    assert again.server.pool.manager._num_allocated_chunks == 0


def test_a_changed_chunk_size_starts_a_new_region(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    again = start_tier(kv_bytes_per_chunk=KV_BYTES_PER_CHUNK // 2)
    assert again.server.region.kv_bytes_per_chunk == KV_BYTES_PER_CHUNK // 2
    assert again.server.region.region_id != region.region_id


def test_a_changed_policy_starts_a_new_region(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    again = start_tier(cache_policy="arc")
    assert again.server.region.region_id != region.region_id


def test_a_truncated_segment_starts_a_new_region(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()
    os.truncate(region.segments[0][0], 0)

    again = start_tier()
    assert again.server.region.region_id != region.region_id
    for path, _, length in again.server.region.segments:
        assert os.stat(path).st_size == length


def test_a_policy_from_a_module_path_saves_no_snapshot(start_tier, processes):
    fields = {"cache_policy": "LRUCachePolicy", "cache_policy_module_path": "vllm.v1.kv_offload.cpu.policies.lru"}
    first = start_tier(**fields)
    store(attach_scheduler(processes, first.address, "engine-a", with_worker=True), "r1", [0])
    first.stop()
    assert not os.path.exists(os.path.join(first.server.config.region_dir, SNAPSHOT_FILE_NAME))

    again = start_tier(**fields)
    assert again.server.pool.manager._num_allocated_chunks == 0


def test_the_snapshot_is_read_once(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    again = start_tier()
    assert again.server.region.region_id == region.region_id
    assert Snapshot.load(tier.server.config.region_dir) is None, "removed at once"


def test_a_start_removes_the_temporary_file_a_failed_save_left(start_tier, processes):
    tier = start_tier()
    tier.stop()
    tmp = os.path.join(tier.server.config.region_dir, f"{SNAPSHOT_FILE_NAME}.tmp")
    with open(tmp, "wb") as f:
        f.write(b"cut short")

    start_tier()
    assert not os.path.exists(tmp)


def test_region_files_without_a_snapshot_are_removed_and_other_files_kept(tmp_path, server_clock):
    stray = tmp_path / REGION_FILE_NAME
    stray.write_bytes(b"left by an earlier server")
    stray_segment = tmp_path / f"{REGION_FILE_NAME}.1"
    stray_segment.write_bytes(b"left by an earlier server")
    other = tmp_path / "other-file"
    other.write_bytes(b"not the region's")

    from ..serving import RunningTier
    from .conftest import server_config

    tier = RunningTier(server_config(tmp_path), server_clock)
    try:
        region = tier.server.region
        assert sorted(os.listdir(tmp_path)) == sorted(
            [os.path.basename(path) for path, _, _ in region.segments] + ["other-file", "tier.sock"]
        )
        assert stray.read_bytes()[:25] == bytes(25)
        assert other.exists()
    finally:
        tier.stop()


def test_a_trailing_slash_in_the_region_dir_still_restores(start_tier, processes, server_clock):
    """The config normalizes --region-dir, so '/dir/' and '/dir' are one pool."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    from ..serving import RunningTier
    from .conftest import server_config

    slashed = RunningTier(server_config(f"{tier.server.config.region_dir}/"), server_clock)
    try:
        assert slashed.server.config.region_dir == tier.server.config.region_dir
        assert slashed.server.region.region_id == region.region_id
    finally:
        slashed.stop()


def test_a_snapshot_does_not_restore_over_files_another_instance_created(start_tier, processes, tmp_path):
    """A snapshot names the files the instance created, not what is at their
    paths when it saves: an instance that overlaps it and replaces the files
    before the old one saves must not make the snapshot describe the new files."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region

    # Another instance replaces the files under the same names and lengths, while
    # the old one is still serving (a hard link keeps the old inodes from reuse).
    for i, (path, _, length) in enumerate(region.segments):
        os.link(path, tmp_path / f"old-{i}")
        os.unlink(path)
        with open(path, "wb") as f:
            f.truncate(length)
    tier.stop()  # the old instance drains and saves, after the replacement

    again = start_tier()
    assert again.server.region.region_id != region.region_id
    assert again.server.pool.manager._num_allocated_chunks == 0


def test_the_region_dir_symlink_is_kept_for_the_engines(start_tier, processes, tmp_path, server_clock):
    """The engines open the paths the server sends them, in their own containers,
    where the symlink's target may not be at the resolved path."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)

    from ..serving import RunningTier
    from .conftest import server_config

    tier = RunningTier(server_config(str(link)), server_clock)
    try:
        assert tier.server.config.region_dir == str(link)
        assert tier.server.region.segments[0][0].startswith(f"{link}/")
        attach_scheduler(processes, tier.address, "engine-a", with_worker=True)
    finally:
        tier.stop()


@pytest.mark.parametrize("failure", ["io", "records"])
def test_a_save_that_fails_is_logged_and_leaves_no_snapshot(start_tier, processes, monkeypatch, failure):
    """The docstring's promise: a failed save is logged, does not raise out of
    save_snapshot, and leaves the next start empty, whether writing the file or
    building the records failed."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region

    def fail(*args, **kwargs):
        raise OSError("disk full")

    if failure == "io":
        monkeypatch.setattr(Snapshot, "save", fail)
    else:
        monkeypatch.setattr(tier.server.pool, "to_snapshot", fail)
    tier.server.save_snapshot()  # raises if the failure is not caught
    tier.stop()

    again = start_tier()
    assert again.server.region.region_id != region.region_id


def test_a_snapshot_that_cannot_be_removed_fails_the_start(start_tier, processes, monkeypatch):
    """In /dev/shm (sticky), another uid's snapshot cannot be unlinked. Restoring it
    anyway would let a later start restore it again, after this instance wrote
    other KV into its chunks, so the start fails instead."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    tier.stop()

    def denied(*args, **kwargs):
        raise PermissionError("another uid's file")

    monkeypatch.setattr("kvpoold.server.snapshot.os.unlink", denied)
    with pytest.raises(SnapshotNotRemoved):
        start_tier()


def test_a_temporary_file_that_cannot_be_removed_does_not_stop_the_start(start_tier, processes, monkeypatch, caplog):
    """No start reads the temporary file, so failing to delete it is only logged."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()
    real_unlink = os.unlink

    def denied_for_temporary(name, *args, **kwargs):
        if name != os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME):
            raise PermissionError("another uid's file")
        real_unlink(name, *args, **kwargs)

    monkeypatch.setattr("kvpoold.server.snapshot.os.unlink", denied_for_temporary)
    caplog.clear()
    again = start_tier()
    assert again.server.region.region_id == region.region_id, "the snapshot still restored"
    assert any("Could not remove" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_an_unreadable_snapshot_starts_a_new_region(start_tier, processes):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()
    path = os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME)
    os.unlink(path)
    os.symlink(tier.server.config.region_dir, path)  # opening it fails; unlinking removes the link

    again = start_tier()
    assert again.server.region.region_id != region.region_id


def test_a_snapshot_of_another_pool_is_refused_with_a_warning(start_tier, processes, caplog):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    caplog.clear()
    again = start_tier(cache_policy="arc")
    assert again.server.region.region_id != region.region_id
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("LRU" in message for message in warnings), warnings


def test_a_start_with_no_snapshot_logs_no_warning(start_tier, caplog):
    """A first start, or one after a crash, is normal: nothing to warn about."""
    caplog.clear()
    start_tier()
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [], warnings


def test_an_unknown_cache_policy_fails_the_start_before_the_snapshot_is_touched(start_tier, processes, tmp_path):
    """A bad --cache-policy is rejected before any file, the snapshot included, is
    touched: the snapshot stays on disk for a corrected start."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()
    snapshot_path = os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME)
    assert os.path.exists(snapshot_path)

    from ..serving import RunningTier
    from .conftest import server_config

    with pytest.raises(ValueError):
        RunningTier(server_config(tier.server.config.region_dir, cache_policy="no-such-policy"), None)
    assert os.path.exists(snapshot_path), "the snapshot was not removed"
    also = RunningTier(server_config(tier.server.config.region_dir), None)
    try:
        assert also.server.region.region_id == region.region_id
    finally:
        also.stop()


def test_an_error_in_restore_propagates_out_of_the_start(start_tier, processes, monkeypatch):
    """Only SnapshotRefused starts a new region; any other exception is a bug and
    stops the start, though the snapshot file is already gone."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    tier.stop()

    def boom(cls, snapshot, now, **pool_args):
        raise RuntimeError("a bug in restore")

    monkeypatch.setattr(Pool, "from_snapshot", classmethod(boom))
    with pytest.raises(RuntimeError, match="a bug in restore"):
        from ..serving import RunningTier
        from .conftest import server_config

        RunningTier(server_config(tier.server.config.region_dir), None)


def test_a_failed_save_leaves_the_next_start_empty(start_tier, processes, monkeypatch):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Snapshot, "save", fail)
    tier.stop()

    again = start_tier()
    assert again.server.region.region_id != region.region_id


# --- Re-attach --------------------------------------------------------------------


def wait_until_attached(client: KVPooldClient, timeout_s: float = 5.0) -> None:
    """Run step boundaries until the client has attached again, or fail."""
    deadline = time.monotonic() + timeout_s
    while not client.attached and time.monotonic() < deadline:
        client.end_step([])
        time.sleep(0.01)
    assert client.attached


def engine_client(address: str, client_id: str = "engine-b") -> KVPooldClient:
    return KVPooldClient(
        address,
        client_id,
        KV_BYTES_PER_CHUNK,
        attach_timeout_ms=2000,
        call_timeout_ms=200,
        submit_timeout_ms=2000,
    )


def test_a_client_reattaches_after_a_clean_restart_and_loads_the_same_chunks(start_tier, processes):
    """The server restarts on the same region; a client of an engine that kept
    running attaches again, and a key stored before the restart loads from the
    same chunk."""
    tier = start_tier()
    scheduler = attach_scheduler(processes, tier.address, "engine-a", with_worker=True)
    stored = store(scheduler, "r1", [0])

    client = engine_client(tier.address)
    assert client.attach(rank=None) is not None
    old_session = client._session
    tier.stop()
    assert client.lookup("r2", key(0)) == "miss"  # the call notices the drop
    assert not client.attached
    assert client._session is not old_session

    again = start_tier()
    wait_until_attached(client)
    assert client.attached
    assert client.session_id.encode() in again.server._client_id_by_identity
    assert client.lookup("r2", key(0)) == "retry"
    time.sleep(0.05)
    assert client.lookup("r2", key(0)) == "hit_pending"
    assert client.commit_hits("r2", [key(0)])
    time.sleep(0.05)
    assert client.lookup("r2", key(0)) == "hit"
    assert client.prepare_load("r2", [key(0)], [None]) == stored.chunk_ids
    client.complete_transfers([("r2", CompletedTransfer(keys=[key(0)], store=False, success=True))])
    client.request_finished("r2")
    barrier(scheduler)
    assert stats(again.server.pool, again.server.pool.clients["engine-b"])["client_pins"] == 0
    check(again.server.pool)
    client.close()


def test_completions_of_copies_started_before_the_restart_are_ignored(start_tier, processes, server_clock):
    """A copy in flight at the stop is covered by the snapshot's restored
    records. The engine reports it after the re-attach, under a call id its new
    client does not know, and the server frees nothing twice."""
    tier = start_tier()
    scheduler = attach_scheduler(processes, tier.address, "engine-a", with_worker=True)
    store(scheduler, "r1", [0])
    committed = commit(scheduler, "r2", [0])
    assert committed is not None
    barrier(scheduler)
    tier.stop()

    again = start_tier()
    client = engine_client(tier.address, "engine-a")
    assert client.attach(rank=None) is not None
    # The completion names the old commit. The server restored it as a departed
    # client's records, so it releases nothing there: the new session holds none.
    client.complete_transfers([("r2", CompletedTransfer(keys=[key(0)], store=False, success=True))])
    barrier(scheduler)
    assert stats(again.server.pool, again.server.pool.clients["engine-a"])["client_pins"] == 0
    [restored] = again.server.pool.departed
    assert stats(again.server.pool, restored)["num_pinned_chunks"] == 1
    assert committed.call_id not in again.server.pool.clients["engine-a"].loads
    check(again.server.pool)

    server_clock.advance(again.server.config.transfer_timeout_seconds)
    barrier(scheduler)
    assert again.server.pool.departed == []
    assert stats(again.server.pool, again.server.pool.clients["engine-a"])["num_pinned_chunks"] == 0
    check(again.server.pool)
    client.close()


def test_a_snapshot_from_another_vllm_starts_a_new_region(start_tier, processes, caplog):
    """The records and the region split are vLLM internals, so a snapshot is
    used only by the vLLM that wrote it."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    path = os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME)
    snapshot = Snapshot.load(tier.server.config.region_dir)
    assert snapshot is not None
    with open(path, "wb") as f:
        f.write(msgspec.msgpack.encode(msgspec.structs.replace(snapshot, vllm_version="0.0.0")))

    caplog.clear()
    again = start_tier()
    assert again.server.region.region_id != region.region_id
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("0.0.0" in message for message in warnings), warnings


def test_a_snapshot_with_another_segment_count_starts_a_new_region(start_tier, processes, caplog):
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    path = os.path.join(tier.server.config.region_dir, SNAPSHOT_FILE_NAME)
    snapshot = Snapshot.load(tier.server.config.region_dir)
    assert snapshot is not None
    with open(path, "wb") as f:
        f.write(msgspec.msgpack.encode(msgspec.structs.replace(snapshot, num_segments=1)))

    caplog.clear()
    again = start_tier()
    assert again.server.region.region_id != region.region_id
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("segments" in message for message in warnings), warnings


def test_a_region_check_oserror_starts_a_new_region(start_tier, processes, monkeypatch, caplog):
    """A region file that cannot be stat'ed is a region this start cannot use,
    not a bug: it starts empty. Other exceptions still propagate."""
    tier = start_tier()
    store(attach_scheduler(processes, tier.address, "engine-a", with_worker=True), "r1", [0])
    region = tier.server.region
    tier.stop()

    def denied(self, region_dir, kv_bytes_per_chunk, num_chunks):
        raise PermissionError("search permission denied")

    monkeypatch.setattr(Snapshot, "check_region", denied)
    caplog.clear()
    again = start_tier()
    assert again.server.region.region_id != region.region_id
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("search permission denied" in message for message in warnings), warnings
