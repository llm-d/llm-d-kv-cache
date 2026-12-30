"""Unit tests for crawler path discovery (post-#611 layout walker)."""

import os
import queue
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config  # noqa: E402
from processes import crawler  # noqa: E402
from processes.crawler import (  # noqa: E402
    get_hex_modulo_ranges,
    hex_to_int,
    stream_cache_files_with_mapper,
)


class TestHexHelpers:
    def test_hex_to_int_valid(self):
        assert hex_to_int("abc") == 0xABC
        assert hex_to_int("000") == 0

    def test_hex_to_int_invalid(self):
        assert hex_to_int("not_hex") is None

    def test_hex_to_int_rejects_non_plain_hex(self):
        for bad in ("0x1", "0X1", "-01", "+01", "a_b", " a ", ""):
            assert hex_to_int(bad) is None
        assert hex_to_int("ABC") == 0xABC


class TestStreamCacheFilesWithMapper:
    def test_stream_new_layout_yields_bins(self, new_layout_cache: Path):
        paths = sorted(stream_cache_files_with_mapper(new_layout_cache))
        names = {p.name for p in paths}
        assert names == {"block1.bin", "block2.bin", "other.bin", "rank1.bin"}
        assert "skip.bin" not in names

    def test_skips_base_dir_without_rank_suffix(self, new_layout_cache: Path):
        paths = list(stream_cache_files_with_mapper(new_layout_cache))
        assert all("config.json" not in str(p) for p in paths)
        assert all(p.suffix == ".bin" for p in paths)

    def test_hex_modulo_filter(self, new_layout_cache: Path):
        # abc: 0xabc % 16 == 12; def: 0xdef % 16 == 15; 000: % 16 == 0
        paths_mod_12 = list(stream_cache_files_with_mapper(new_layout_cache, (12, 12)))
        assert {p.name for p in paths_mod_12} == {"block1.bin", "block2.bin"}

        paths_mod_0 = list(stream_cache_files_with_mapper(new_layout_cache, (0, 0)))
        assert {p.name for p in paths_mod_0} == {"rank1.bin"}

    def test_multiple_ranks(self, new_layout_cache: Path):
        paths = list(stream_cache_files_with_mapper(new_layout_cache))
        rank_dirs = {p.parts[-4] for p in paths}
        assert "model_abc123def456_r0" in rank_dirs
        assert "model_abc123def456_r1" in rank_dirs

    def test_missing_cache_path(self, tmp_path: Path):
        missing = tmp_path / "missing"
        assert list(stream_cache_files_with_mapper(missing)) == []

    def test_nested_rank_dir_is_discovered(self, tmp_path: Path):
        """Rank dirs may sit under extra prefixes; _iter_rank_dirs walks recursively."""
        cache = tmp_path / "cache"
        rank = cache / "extra" / "nested" / "model_abc123def456_r0"
        (rank / "abc" / "de_g0").mkdir(parents=True)
        (rank / "abc" / "de_g0" / "nested.bin").write_bytes(b"n")

        paths = list(stream_cache_files_with_mapper(cache))
        assert {p.name for p in paths} == {"nested.bin"}

    def test_malformed_first_level_bucket_skipped(self, new_layout_cache: Path):
        paths = list(stream_cache_files_with_mapper(new_layout_cache))
        assert all(p.name != "skip.bin" for p in paths)

    def test_legacy_rank_layout_bf16_and_fp16(self, tmp_path: Path):
        cache = tmp_path / "cache"
        stem = "a" * 64
        bf16_file = cache / "llama" / "rank_0" / "bf16" / "abc" / "de_g0" / f"{stem}.bin"
        fp16_file = cache / "llama" / "rank_0" / "fp16" / "def" / "01_g0" / f"{'b' * 64}.bin"
        deep_legacy = (
            cache
            / "llama"
            / "block_size_16_blocks_per_file_256"
            / "tp_1_pp_size_1_pcp_size_1"
            / "rank_1"
            / "bf16"
            / "000"
            / "00"
            / "legacy.bin"
        )
        for path in (bf16_file, fp16_file, deep_legacy):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")

        old = time.time() - 600
        for d in (
            cache / "llama" / "rank_0",
            cache / "llama" / "rank_0" / "bf16",
            cache / "llama" / "rank_0" / "fp16",
        ):
            os.utime(d, (old, old))

        fq: queue.Queue[str] = queue.Queue()
        empty_seen: list[str] = []
        paths = list(
            stream_cache_files_with_mapper(
                cache,
                folder_queue=fq,
                on_empty_folder_discovered=empty_seen.append,
                dir_cleanup_ttl_seconds=120.0,
            )
        )
        assert {p.name for p in paths} == {bf16_file.name, fp16_file.name, "legacy.bin"}
        assert fq.empty()
        assert empty_seen == []

    @pytest.mark.parametrize("sibling", ["01", "abc", "abcd"])
    def test_nested_rank_dir_discovered_alongside_hex_siblings(self, tmp_path: Path, sibling: str):
        cache = tmp_path / "cache"
        nested_file = cache / "extra" / "nested" / "model_abc123def456_r0" / "abc" / "de_g0" / "nested.bin"
        decoy_file = cache / "extra" / "nested" / sibling / "de_g0" / "decoy.bin"
        for path in (nested_file, decoy_file):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"n")

        paths = list(stream_cache_files_with_mapper(cache))
        assert [p.name for p in paths] == ["nested.bin"]

    def test_nested_rank_dir_discovered_alongside_all_hex_siblings(self, tmp_path: Path):
        cache = tmp_path / "cache"
        nested_file = cache / "extra" / "nested" / "model_abc123def456_r0" / "abc" / "de_g0" / "nested.bin"
        nested_file.parent.mkdir(parents=True)
        nested_file.write_bytes(b"n")
        for sibling in ("01", "abc", "abcd"):
            decoy_file = cache / "extra" / "nested" / sibling / "de_g0" / "decoy.bin"
            decoy_file.parent.mkdir(parents=True)
            decoy_file.write_bytes(b"d")

        paths = list(stream_cache_files_with_mapper(cache))
        assert [p.name for p in paths] == ["nested.bin"]

    @pytest.mark.parametrize(
        ("width", "bucket", "wrong_buckets"),
        [
            (1, "a", ("ab", "abc")),
            (3, "abc", ("a", "ab", "abcd", "abcde")),
            (5, "abcde", ("a", "abc", "abcd")),
        ],
    )
    def test_configurable_hex_bucket_len(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        width: int,
        bucket: str,
        wrong_buckets: tuple[str, ...],
    ):
        monkeypatch.setenv("HEX_BUCKET_LEN", str(width))
        hex_bucket_len = Config.from_env().to_dict()["hex_bucket_len"]
        assert hex_bucket_len == width

        cache = tmp_path / "cache"
        new_file = cache / "model_abc123def456_r0" / bucket / "de_g0" / "new.bin"
        old_file = cache / "llama" / "rank_0" / "bf16" / bucket / "de_g0" / "old.bin"
        for path in (new_file, old_file):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")
        for wrong in wrong_buckets:
            wrong_file = cache / "model_abc123def456_r0" / wrong / "de_g0" / "wrong.bin"
            wrong_file.parent.mkdir(parents=True)
            wrong_file.write_bytes(b"w")

        paths = list(stream_cache_files_with_mapper(cache, hex_bucket_len=hex_bucket_len))
        assert {p.name for p in paths} == {"new.bin", "old.bin"}

        target_shard = int(bucket, 16) % 16
        seen_by_shard: dict[int, set[str]] = {}
        for shard in range(16):
            found = {
                p.name for p in stream_cache_files_with_mapper(cache, (shard, shard), hex_bucket_len=hex_bucket_len)
            }
            if found:
                seen_by_shard[shard] = found
        assert seen_by_shard == {target_shard: {"new.bin", "old.bin"}}

    def test_wrong_width_and_non_hex_buckets_skipped(self, tmp_path: Path):
        cache = tmp_path / "cache"
        rank = cache / "model_abc123def456_r0"
        invalid_buckets = {
            "ab": "short.bin",
            "abcd": "long.bin",
            "xyz": "nonhex.bin",
            "0x1": "prefixed.bin",
            "-01": "signed.bin",
            "a_b": "underscored.bin",
        }
        for bucket, name in invalid_buckets.items():
            f = rank / bucket / "de_g0" / name
            f.parent.mkdir(parents=True)
            f.write_bytes(b"b")
        valid = rank / "abc" / "de_g0" / "valid.bin"
        valid.parent.mkdir(parents=True)
        valid.write_bytes(b"v")

        paths = list(stream_cache_files_with_mapper(cache, hex_bucket_len=3))
        assert [p.name for p in paths] == ["valid.bin"]

    def test_nonempty_rank_dir_not_queued_as_empty(self, tmp_path: Path):
        cache = tmp_path / "cache"
        wrong_width_rank = cache / "wrong_width_r0"
        non_hex_rank = cache / "non_hex_r0"
        stray_file_rank = cache / "stray_file_r0"
        empty_rank = cache / "empty_model_r0"

        wrong_file = wrong_width_rank / "ab" / "de_g0" / "wrong.bin"
        wrong_file.parent.mkdir(parents=True)
        wrong_file.write_bytes(b"w")
        (non_hex_rank / "not_hex").mkdir(parents=True)
        stray_file_rank.mkdir(parents=True)
        (stray_file_rank / "metadata.json").write_text("{}")
        empty_rank.mkdir(parents=True)

        old = time.time() - 600
        for rank in (wrong_width_rank, non_hex_rank, stray_file_rank, empty_rank):
            os.utime(rank, (old, old))

        fq: queue.Queue[str] = queue.Queue()
        empty_seen: list[str] = []
        list(
            stream_cache_files_with_mapper(
                cache,
                hex_bucket_len=3,
                folder_queue=fq,
                on_empty_folder_discovered=empty_seen.append,
                dir_cleanup_ttl_seconds=120.0,
            )
        )
        queued: list[str] = []
        while not fq.empty():
            queued.append(fq.get_nowait())
        assert queued == [str(empty_rank)]
        assert empty_seen == [str(empty_rank)]

    def test_symlink_cycles_skipped_safely(self, tmp_path: Path):
        cache = tmp_path / "cache"
        rank = cache / "extra" / "model_abc123def456_r0"
        ok = rank / "abc" / "de_g0" / "ok.bin"
        ok.parent.mkdir(parents=True)
        ok.write_bytes(b"o")
        legacy_rank = cache / "llama" / "rank_0"
        legacy_rank.mkdir(parents=True)

        os.symlink(cache, cache / "extra" / "loop_root")
        os.symlink(cache / "extra", cache / "extra" / "loop_self")
        os.symlink(cache / "llama", legacy_rank / "loop_dtype")
        os.symlink(rank, rank / "def")
        os.symlink(rank / "abc", rank / "abc" / "loop_l2")

        paths = list(stream_cache_files_with_mapper(cache))
        assert [p.name for p in paths] == ["ok.bin"]

    @pytest.mark.parametrize(
        ("width", "buckets"),
        [
            (1, ("0", "1", "2")),
            (3, ("ab0", "ab1", "ab2")),
            (5, ("abcd0", "abcd1", "abcd2")),
        ],
    )
    def test_off_shard_bucket_io_skipped(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        width: int,
        buckets: tuple[str, str, str],
    ):
        cache = tmp_path / "cache"
        rank = cache / "model_abc123def456_r0"
        for bucket in buckets:
            f = rank / bucket / "de_g0" / f"{bucket}.bin"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"x")

        scanned: list[str] = []
        emptiness_checked: list[str] = []
        real_safe_scandir = crawler.safe_scandir
        real_is_dir_empty = crawler.is_dir_empty

        def recording_safe_scandir(path: str, op_watch=None):
            scanned.append(path)
            return real_safe_scandir(path, op_watch)

        def recording_is_dir_empty(path: str):
            emptiness_checked.append(path)
            return real_is_dir_empty(path)

        monkeypatch.setattr(crawler, "safe_scandir", recording_safe_scandir)
        monkeypatch.setattr(crawler, "is_dir_empty", recording_is_dir_empty)

        files = list(stream_cache_files_with_mapper(cache, (0, 0), hex_bucket_len=width))
        assert [f.name for f in files] == [f"{buckets[0]}.bin"]

        for off_shard in buckets[1:]:
            off_path = str(rank / off_shard)
            assert off_path not in scanned
            assert off_path not in emptiness_checked

    @pytest.mark.parametrize("prefix", ["extra_r1", "rank_0"])
    def test_nested_rank_under_rank_like_prefixes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        prefix: str,
    ):
        cache = tmp_path / "cache"
        prefix_dir = cache / prefix
        nested_dir = prefix_dir / "nested"
        nested_rank = nested_dir / "model_abc123def456_r0"
        direct_rank = prefix_dir / "direct_abc123def456_r0"
        nested_stem = f"{'c' * 64}.bin"

        files = [
            nested_rank / "abc" / "de_g0" / nested_stem,
            nested_rank / "ab0" / "de_g0" / "ab0.bin",
            nested_rank / "ab1" / "de_g0" / "ab1.bin",
            direct_rank / "def" / "01_g0" / "direct.bin",
        ]
        for path in files:
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")

        old = time.time() - 600
        for d in (prefix_dir, nested_dir, nested_rank, direct_rank):
            os.utime(d, (old, old))

        fq: queue.Queue[str] = queue.Queue()
        empty_seen: list[str] = []
        seen_by_shard: dict[int, list[str]] = {}
        for shard in range(16):
            found = [
                p.name
                for p in stream_cache_files_with_mapper(
                    cache,
                    (shard, shard),
                    folder_queue=fq,
                    on_empty_folder_discovered=empty_seen.append,
                    dir_cleanup_ttl_seconds=120.0,
                )
            ]
            if found:
                seen_by_shard[shard] = found
        assert seen_by_shard == {
            0: ["ab0.bin"],
            1: ["ab1.bin"],
            12: [nested_stem],
            15: ["direct.bin"],
        }
        assert fq.empty()
        assert empty_seen == []

        scanned: list[str] = []
        emptiness_checked: list[str] = []
        real_safe_scandir = crawler.safe_scandir
        real_is_dir_empty = crawler.is_dir_empty

        def recording_safe_scandir(path: str, op_watch=None):
            scanned.append(path)
            return real_safe_scandir(path, op_watch)

        def recording_is_dir_empty(path: str):
            emptiness_checked.append(path)
            return real_is_dir_empty(path)

        monkeypatch.setattr(crawler, "safe_scandir", recording_safe_scandir)
        monkeypatch.setattr(crawler, "is_dir_empty", recording_is_dir_empty)

        shard_12 = list(stream_cache_files_with_mapper(cache, (12, 12)))
        assert [p.name for p in shard_12] == [nested_stem]
        for off_path in (str(nested_rank / "ab0"), str(nested_rank / "ab1"), str(direct_rank / "def")):
            assert off_path not in scanned
            assert off_path not in emptiness_checked

    @pytest.mark.parametrize("dtype", ["bf16", "fp16"])
    def test_legacy_bf16_and_fp16_single_yield_and_no_off_shard_io(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: str,
    ):
        cache = tmp_path / "cache"
        dtype_dir = cache / "llama" / "rank_0" / dtype
        buckets = ("ab0", "ab1", "ab2")
        for bucket in buckets:
            f = dtype_dir / bucket / "de_g0" / f"{bucket}.bin"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"x")

        seen_by_shard: dict[int, list[str]] = {}
        for shard in range(16):
            found = [p.name for p in stream_cache_files_with_mapper(cache, (shard, shard))]
            if found:
                seen_by_shard[shard] = found
        assert seen_by_shard == {0: ["ab0.bin"], 1: ["ab1.bin"], 2: ["ab2.bin"]}

        scanned: list[str] = []
        emptiness_checked: list[str] = []
        real_safe_scandir = crawler.safe_scandir
        real_is_dir_empty = crawler.is_dir_empty

        def recording_safe_scandir(path: str, op_watch=None):
            scanned.append(path)
            return real_safe_scandir(path, op_watch)

        def recording_is_dir_empty(path: str):
            emptiness_checked.append(path)
            return real_is_dir_empty(path)

        monkeypatch.setattr(crawler, "safe_scandir", recording_safe_scandir)
        monkeypatch.setattr(crawler, "is_dir_empty", recording_is_dir_empty)

        shard_0 = list(stream_cache_files_with_mapper(cache, (0, 0)))
        assert [p.name for p in shard_0] == ["ab0.bin"]
        for off_shard in buckets[1:]:
            off_path = str(dtype_dir / off_shard)
            assert off_path not in scanned
            assert off_path not in emptiness_checked

    @pytest.mark.parametrize("rank_subpath", ["llama/rank_0/bf16", "model_abc123def456_r0"])
    def test_symlink_leaf_files_skipped_without_eloop(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        rank_subpath: str,
    ):
        cache = tmp_path / "cache"
        leaf_dir = cache / rank_subpath / "abc" / "de_g0"
        leaf_dir.mkdir(parents=True)
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"outside")
        os.symlink(outside, leaf_dir / "alias.bin")
        os.symlink("loop.bin", leaf_dir / "loop.bin")
        real = leaf_dir / "real.bin"
        real.write_bytes(b"real")
        os.utime(real, (1, 1))

        assert list(stream_cache_files_with_mapper(cache)) == [real]

        deletion = threading.Event()
        deletion.set()
        shutdown = threading.Event()
        file_queue: queue.Queue[str] = queue.Queue()
        result_queue: queue.Queue = queue.Queue()

        monkeypatch.setattr(crawler, "setup_logging", lambda *args: None)
        monkeypatch.setattr(crawler, "wait_before_rescan", lambda *args, **kwargs: shutdown.set())

        thread = threading.Thread(
            target=crawler.crawler_process,
            args=(
                0,
                (0, 15),
                cache,
                {
                    "file_queue_min_size": 1,
                    "file_queue_maxsize": 10,
                    "file_access_time_threshold_minutes": 0,
                },
                deletion,
                file_queue,
                result_queue,
                shutdown,
            ),
        )
        thread.start()
        try:
            thread.join(2)
            assert not thread.is_alive()
        finally:
            shutdown.set()
            thread.join(1)

        queued: list[str] = []
        while not file_queue.empty():
            queued.append(file_queue.get_nowait())
        assert queued == [str(real)]


class TestHexModuloRanges:
    def test_eight_processes(self):
        ranges = get_hex_modulo_ranges(8)
        assert len(ranges) == 8
        assert ranges[0] == (0, 1)
        assert ranges[7] == (14, 15)

    def test_invalid_count_raises(self):
        with pytest.raises(ValueError):
            get_hex_modulo_ranges(3)
