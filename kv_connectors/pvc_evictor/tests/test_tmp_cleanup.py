"""Tests for stale vLLM temp-file cleanup in the crawler."""

import logging
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import processes.crawler as crawler  # noqa: E402
from config import Config  # noqa: E402
from processes.crawler import (  # noqa: E402
    TmpCleanup,
    iter_probe_tmp_files,
    owns_probe_cleanup,
    stream_cache_files_with_mapper,
    sweep_stale_tmp_files,
)
from processes.deleter import delete_batch  # noqa: E402

logger = logging.getLogger("test_tmp_cleanup")

NOW = 1_000_000.0
HASH = "abcdef0123456789"
MINUTE = 60.0


def _aged(path: Path, age_seconds: float, now: float = NOW) -> Path:
    path.write_bytes(b"x")
    os.utime(path, (now - age_seconds, now - age_seconds))
    return path


def _bucket(cache: Path, rank_dir: str = "m_r0") -> Path:
    bucket = cache / rank_dir / "abc" / "de_g0"
    bucket.mkdir(parents=True)
    return bucket


@pytest.fixture
def cache_with_tmp(tmp_path: Path) -> Path:
    """A rank layout holding one real block, one stale temp file and one fresh one."""
    cache = tmp_path / "cache"
    bucket = cache / "model_abc123def456_r0" / "abc" / "de_g0"
    bucket.mkdir(parents=True)
    _aged(bucket / f"{HASH}.bin", age_seconds=99_999)
    _aged(bucket / f"{HASH}.bin_1.tmp", age_seconds=99_999)
    _aged(bucket / f"{HASH}.bin_2.tmp", age_seconds=5)
    # Must never be touched: not vLLM temp-file shapes.
    _aged(bucket / "foo.tmp", age_seconds=99_999)
    _aged(bucket / f"{HASH}.bin_3.tmp.bak", age_seconds=99_999)

    base = cache / "model_abc123def456"
    base.mkdir()
    (base / "config.json").write_text("{}")
    _aged(base / ".o_direct_probe_7.tmp", age_seconds=99_999)
    return cache


def _candidates(cache: Path) -> list[str]:
    out: list[str] = []
    list(stream_cache_files_with_mapper(cache, on_tmp_file_discovered=out.append))
    return out


class TestStreamerReportsTmpFiles:
    def test_tmp_files_go_to_the_callback_not_the_queue(self, cache_with_tmp: Path):
        seen: list[str] = []
        yielded = list(stream_cache_files_with_mapper(cache_with_tmp, on_tmp_file_discovered=seen.append))

        assert [p.name for p in yielded] == [f"{HASH}.bin"]
        assert sorted(os.path.basename(p) for p in seen) == [f"{HASH}.bin_1.tmp", f"{HASH}.bin_2.tmp"]

    def test_without_a_callback_tmp_files_are_ignored(self, cache_with_tmp: Path):
        yielded = list(stream_cache_files_with_mapper(cache_with_tmp))
        assert [p.name for p in yielded] == [f"{HASH}.bin"]

    def test_unrelated_tmp_names_are_never_reported(self, cache_with_tmp: Path):
        names = {os.path.basename(p) for p in _candidates(cache_with_tmp)}
        assert "foo.tmp" not in names
        assert f"{HASH}.bin_3.tmp.bak" not in names

    def test_walker_holds_no_tmp_files_while_paused(self, tmp_path: Path):
        """A crawler pauses at a yield. Every temp file seen before it must already be
        with the cleanup, so that the pause hook can remove it."""
        cache = tmp_path / "cache"
        bucket = _bucket(cache)
        for i in range(20):
            _aged(bucket / f"{HASH}.bin_{i}.tmp", age_seconds=99_999)
        _aged(bucket / f"{HASH}.bin", age_seconds=99_999)
        for i in range(20, 40):
            _aged(bucket / f"{HASH}.bin_{i}.tmp", age_seconds=99_999)
        names = [entry.name for entry in os.scandir(bucket)]
        seen_before_block = [n for n in names[: names.index(f"{HASH}.bin")] if n.endswith(".tmp")]
        cleanup = TmpCleanup(
            cache_path=cache,
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
            chunk_size=1000,
        )

        stream = stream_cache_files_with_mapper(cache, on_tmp_file_discovered=cleanup.on_discovered)
        assert next(stream).name == f"{HASH}.bin"  # paused here
        assert cleanup.pending == len(seen_before_block)
        cleanup.tick()  # the pause hook

        assert cleanup.deleted == len(seen_before_block)
        assert not any((bucket / n).exists() for n in seen_before_block)
        list(stream)
        cleanup.tick()
        assert sorted(p.name for p in bucket.iterdir()) == [f"{HASH}.bin"]


class TestIterProbeTmpFiles:
    def test_finds_probe_file_beside_config_json(self, cache_with_tmp: Path):
        found = {os.path.basename(p) for p in iter_probe_tmp_files(cache_with_tmp)}
        assert found == {".o_direct_probe_7.tmp"}

    def test_finds_probe_file_at_the_cache_root(self, tmp_path: Path):
        cache = tmp_path / "cache"
        cache.mkdir()
        _aged(cache / ".o_direct_probe_1.tmp", age_seconds=10)
        assert [os.path.basename(p) for p in iter_probe_tmp_files(cache)] == [".o_direct_probe_1.tmp"]

    def test_ignores_non_probe_names(self, tmp_path: Path):
        cache = tmp_path / "cache"
        cache.mkdir()
        _aged(cache / "o_direct_probe_1.tmp", age_seconds=10)
        _aged(cache / ".o_direct_probe_x.tmp", age_seconds=10)
        assert list(iter_probe_tmp_files(cache)) == []

    def test_missing_cache_root_yields_nothing(self, tmp_path: Path):
        assert list(iter_probe_tmp_files(tmp_path / "absent")) == []


class TestOwnsProbeCleanup:
    @pytest.mark.parametrize(
        ("hex_modulo_range", "expected"),
        [((0, 15), True), ((0, 1), True), ((2, 3), False), ((8, 15), False), (None, True)],
    )
    def test_only_the_crawler_holding_modulo_zero_owns_probe_files(self, hex_modulo_range, expected):
        assert owns_probe_cleanup(hex_modulo_range) is expected


class TestSweepStaleTmpFiles:
    def test_deletes_stale_keeps_fresh(self, cache_with_tmp: Path):
        bucket = cache_with_tmp / "model_abc123def456_r0" / "abc" / "de_g0"
        deleted, skipped = sweep_stale_tmp_files(
            _candidates(cache_with_tmp),
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
            now=NOW,
        )
        assert (deleted, skipped) == (1, 1)
        assert not (bucket / f"{HASH}.bin_1.tmp").exists()
        assert (bucket / f"{HASH}.bin_2.tmp").exists()
        # The real block and the unrelated files are untouched.
        assert (bucket / f"{HASH}.bin").exists()
        assert (bucket / "foo.tmp").exists()
        assert (bucket / f"{HASH}.bin_3.tmp.bak").exists()

    def test_runs_without_any_deletion_event(self, cache_with_tmp: Path):
        """The sweep takes no deletion event: temp files go whatever the disk usage."""
        deleted, _ = sweep_stale_tmp_files(
            _candidates(cache_with_tmp),
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
            now=NOW,
        )
        assert deleted == 1

    def test_dry_run_counts_but_keeps_the_file(self, cache_with_tmp: Path):
        bucket = cache_with_tmp / "model_abc123def456_r0" / "abc" / "de_g0"
        deleted, _ = sweep_stale_tmp_files(
            _candidates(cache_with_tmp),
            min_age_seconds=3600,
            batch_size=100,
            dry_run=True,
            logger=logger,
            now=NOW,
        )
        assert deleted == 1
        assert (bucket / f"{HASH}.bin_1.tmp").exists()

    @pytest.mark.parametrize("min_age", [0, -1])
    def test_non_positive_age_is_a_no_op(self, cache_with_tmp: Path, min_age):
        bucket = cache_with_tmp / "model_abc123def456_r0" / "abc" / "de_g0"
        assert sweep_stale_tmp_files(
            _candidates(cache_with_tmp),
            min_age_seconds=min_age,
            batch_size=100,
            dry_run=False,
            logger=logger,
            now=NOW,
        ) == (0, 0)
        assert (bucket / f"{HASH}.bin_1.tmp").exists()

    def test_age_boundary_is_inclusive(self, tmp_path: Path):
        exactly = _aged(_bucket(tmp_path / "cache") / f"{HASH}.bin_1.tmp", age_seconds=3600)
        deleted, skipped = sweep_stale_tmp_files(
            [str(exactly)],
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
            now=NOW,
        )
        assert (deleted, skipped) == (1, 0)

    def test_batches_larger_than_the_batch_size(self, tmp_path: Path):
        bucket = _bucket(tmp_path / "cache")
        paths = [str(_aged(bucket / f"{HASH}.bin_{i}.tmp", age_seconds=99_999)) for i in range(7)]
        deleted, _ = sweep_stale_tmp_files(
            paths,
            min_age_seconds=3600,
            batch_size=2,
            dry_run=False,
            logger=logger,
            now=NOW,
        )
        assert deleted == 7
        assert not any(Path(p).exists() for p in paths)

    def test_a_file_touched_between_batches_is_left_alone(self, tmp_path: Path, monkeypatch):
        """Staleness is re-stat'ed per batch, not decided once for the whole sweep.

        Two stale files and a batch size of one: a writer touches the second
        while the first batch is in flight, so only the first is removed.
        """
        bucket = _bucket(tmp_path / "cache")
        first = _aged(bucket / f"{HASH}.bin_1.tmp", age_seconds=99_999)
        second = _aged(bucket / f"{HASH}.bin_2.tmp", age_seconds=99_999)

        real_delete_batch = crawler.delete_batch

        def delete_then_touch(batch, *args, **kwargs):
            result = real_delete_batch(batch, *args, **kwargs)
            if str(first) in batch:
                os.utime(second, None)
            return result

        monkeypatch.setattr(crawler, "delete_batch", delete_then_touch)

        deleted, skipped = sweep_stale_tmp_files(
            [str(first), str(second)],
            min_age_seconds=3600,
            batch_size=1,
            dry_run=False,
            logger=logger,
        )
        assert (deleted, skipped) == (1, 1)
        assert not first.exists()
        assert second.exists()

    def test_eligibility_is_independent_of_the_cache_access_threshold(self, tmp_path: Path):
        """A temp-file threshold below the cache-access threshold still applies (#741).

        Temp threshold 30min, cache-access threshold 60min, both files last
        touched 40min ago: the temp file is stale by its own rule, while the
        cache block stays protected by the access guard in delete_batch().
        """
        bucket = _bucket(tmp_path / "cache")
        now = time.time()
        tmp_file = _aged(bucket / f"{HASH}.bin_1.tmp", age_seconds=40 * MINUTE, now=now)
        block = _aged(bucket / f"{HASH}.bin", age_seconds=40 * MINUTE, now=now)

        deleted, skipped = sweep_stale_tmp_files(
            [str(tmp_file)],
            min_age_seconds=30 * MINUTE,
            batch_size=100,
            dry_run=False,
            logger=logger,
        )
        assert (deleted, skipped) == (1, 0)
        assert not tmp_file.exists()

        # Same age, same thresholds: a cache block is still held back by the guard.
        block_deleted, _, _ = delete_batch([str(block)], False, logger, file_access_time_threshold_minutes=60)
        assert block_deleted == 0
        assert block.exists()

    def test_bucket_left_empty_becomes_reapable(self, tmp_path: Path):
        """A bucket holding only a stale temp file can be rmdir'd once it is gone."""
        bucket = _bucket(tmp_path / "cache")
        _aged(bucket / f"{HASH}.bin_1.tmp", age_seconds=99_999)
        assert list(bucket.iterdir())  # not empty, so the folder cleaner cannot reap it

        sweep_stale_tmp_files(
            [str(bucket / f"{HASH}.bin_1.tmp")],
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
            now=NOW,
        )
        assert list(bucket.iterdir()) == []
        bucket.rmdir()  # what the folder cleaner does on a later pass

    def test_vanished_candidate_is_not_counted(self, tmp_path: Path):
        cache = tmp_path / "cache"
        cache.mkdir()
        assert sweep_stale_tmp_files(
            [str(cache / f"{HASH}.bin_1.tmp")],
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
            now=NOW,
        ) == (0, 1)


class TestTmpCleanupBuffer:
    def _cleanup(self, cache: Path, **kwargs) -> TmpCleanup:
        defaults = dict(
            cache_path=cache,
            min_age_seconds=3600,
            batch_size=100,
            dry_run=False,
            logger=logger,
        )
        return TmpCleanup(**{**defaults, **kwargs})

    def test_buffer_is_bounded_during_discovery(self, tmp_path: Path):
        """Discovery sweeps as soon as the bound is reached instead of retaining every path."""
        bucket = _bucket(tmp_path / "cache")
        paths = [str(_aged(bucket / f"{HASH}.bin_{i}.tmp", age_seconds=99_999)) for i in range(10)]
        cleanup = self._cleanup(tmp_path / "cache", chunk_size=4)

        high_water = 0
        for path in paths:
            cleanup.on_discovered(path)
            high_water = max(high_water, cleanup.pending)

        assert high_water < 4 + 1
        assert cleanup.deleted == 8  # two full chunks; the remaining two are still buffered
        assert cleanup.pending == 2
        cleanup.flush()
        assert cleanup.deleted == 10
        assert not any(Path(p).exists() for p in paths)

    def test_tick_progresses_while_traversal_is_paused(self, tmp_path: Path):
        """What a paused crawler relies on: cleanup without the crawl finishing."""
        bucket = _bucket(tmp_path / "cache")
        stale = _aged(bucket / f"{HASH}.bin_1.tmp", age_seconds=99_999)
        cleanup = self._cleanup(tmp_path / "cache", chunk_size=1000)

        cleanup.on_discovered(str(stale))
        assert cleanup.pending == 1  # nowhere near the chunk bound
        assert stale.exists()

        cleanup.tick()  # the pause hook
        assert cleanup.deleted == 1
        assert cleanup.pending == 0
        assert not stale.exists()

    def test_only_the_owner_sweeps_probe_files(self, cache_with_tmp: Path):
        probe = cache_with_tmp / "model_abc123def456" / ".o_direct_probe_7.tmp"

        not_owner = self._cleanup(cache_with_tmp, owns_probe_files=False)
        not_owner.tick(force_probe=True)
        assert probe.exists()
        assert not_owner.deleted == 0

        owner = self._cleanup(cache_with_tmp, owns_probe_files=True)
        owner.tick(force_probe=True)
        assert owner.deleted == 1
        assert not probe.exists()

    def test_probe_rescan_is_rate_limited_between_pause_ticks(self, cache_with_tmp: Path, monkeypatch):
        """A pause tick must stay cheap: the root is not rescanned on every tick."""
        scans = 0
        cleanup = self._cleanup(cache_with_tmp, owns_probe_files=True, probe_interval_seconds=600.0)

        real_iter = crawler.iter_probe_tmp_files

        def counting_iter(path):
            nonlocal scans
            scans += 1
            return real_iter(path)

        monkeypatch.setattr(crawler, "iter_probe_tmp_files", counting_iter)

        cleanup.tick()
        cleanup.tick()
        cleanup.tick()
        assert scans == 1
        cleanup.tick(force_probe=True)
        assert scans == 2


class TestConfig:
    def test_tmp_cleanup_is_off_by_default(self, monkeypatch):
        monkeypatch.delenv("ENABLE_TMP_CLEANUP", raising=False)
        monkeypatch.delenv("TMP_FILE_MIN_AGE_MINUTES", raising=False)
        config = Config.from_env()
        assert config.enable_tmp_cleanup is False
        assert config.tmp_file_min_age_minutes == 1440.0
        config.validate()

    def test_env_enables_it(self, monkeypatch):
        monkeypatch.setenv("ENABLE_TMP_CLEANUP", "true")
        monkeypatch.setenv("TMP_FILE_MIN_AGE_MINUTES", "60")
        config = Config.from_env()
        assert config.enable_tmp_cleanup is True
        assert config.tmp_file_min_age_minutes == 60.0
        config.validate()

    def test_knobs_reach_the_worker_processes(self, monkeypatch):
        monkeypatch.setenv("ENABLE_TMP_CLEANUP", "true")
        monkeypatch.setenv("TMP_FILE_MIN_AGE_MINUTES", "30")
        as_dict = Config.from_env().to_dict()
        assert as_dict["enable_tmp_cleanup"] is True
        assert as_dict["tmp_file_min_age_minutes"] == 30.0

    @pytest.mark.parametrize("value", ["0", "-5"])
    def test_non_positive_age_is_rejected_when_enabled(self, monkeypatch, value):
        monkeypatch.setenv("ENABLE_TMP_CLEANUP", "true")
        monkeypatch.setenv("TMP_FILE_MIN_AGE_MINUTES", value)
        with pytest.raises(ValueError, match="TMP_FILE_MIN_AGE_MINUTES"):
            Config.from_env().validate()

    @pytest.mark.parametrize("value", ["0", "-5"])
    def test_non_positive_age_is_allowed_when_disabled(self, monkeypatch, value):
        monkeypatch.setenv("ENABLE_TMP_CLEANUP", "false")
        monkeypatch.setenv("TMP_FILE_MIN_AGE_MINUTES", value)
        Config.from_env().validate()
