"""Tests for deleter process helper functions and event publishing integration."""

import importlib.util
import json
import logging
import os
import random
import sys
import threading
import types
from pathlib import Path

import pytest

PVC_ROOT = Path(__file__).resolve().parents[1]


def _load_deleter():
    """Load deleter module with stubs for utils.system."""
    utils_pkg = types.ModuleType("utils")
    utils_pkg.__path__ = [str(PVC_ROOT / "utils")]
    utils_system = types.ModuleType("utils.system")
    utils_system.setup_logging = lambda *args, **kwargs: None

    sentinel = object()
    saved = {}
    for name in ["utils", "utils.system"]:
        saved[name] = sys.modules.get(name, sentinel)

    sys.modules["utils"] = utils_pkg
    sys.modules["utils.system"] = utils_system

    try:
        spec = importlib.util.spec_from_file_location(
            "processes.deleter",
            PVC_ROOT / "processes" / "deleter.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for name, previous in saved.items():
            if previous is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    return mod


_deleter = _load_deleter()
extract_block_hash = _deleter.extract_block_hash
extract_model_name = _deleter.extract_model_name
delete_file_batch = _deleter.delete_file_batch


@pytest.fixture(autouse=True)
def _clear_model_name_cache():
    _deleter._model_name_cache.clear()
    _deleter._model_name_misses.clear()
    yield
    _deleter._model_name_cache.clear()
    _deleter._model_name_misses.clear()


def _write_config(cache_path: Path, base_dir_name: str, model_name: str) -> None:
    base_dir = cache_path / base_dir_name
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "config.json").write_text(json.dumps({"model_name": model_name}))


# -- extract_block_hash tests --


def test_extract_block_hash_valid_path():
    path = "/cache/my-model_abc123def456_r0/abc/de_g0/abcdef0123456789.bin"
    assert extract_block_hash(path) == 0xABCDEF0123456789


def test_extract_block_hash_all_zeros():
    path = "/cache/0000000000000000.bin"
    assert extract_block_hash(path) == 0


def test_extract_block_hash_max_value():
    path = "/cache/ffffffffffffffff.bin"
    assert extract_block_hash(path) == 0xFFFFFFFFFFFFFFFF


def test_extract_block_hash_not_bin_extension():
    assert extract_block_hash("/cache/abcdef0123456789.txt") is None


def test_extract_block_hash_no_extension():
    assert extract_block_hash("/cache/abcdef0123456789") is None


def test_extract_block_hash_wrong_hex_length_short():
    assert extract_block_hash("/cache/abcdef.bin") is None


def test_extract_block_hash_wrong_hex_length_long():
    assert extract_block_hash("/cache/abcdef01234567890.bin") is None


def test_extract_block_hash_invalid_hex_chars():
    assert extract_block_hash("/cache/ghijklmnopqrstuv.bin") is None


def test_extract_block_hash_ignores_vllm_tmp_files():
    # Removing a temp file must not publish a BlockRemoved event.
    assert extract_block_hash("/cache/m_r0/abc/de_g0/abcdef0123456789.bin_123.tmp") is None
    assert extract_block_hash("/cache/.o_direct_probe_123.tmp") is None


def test_extract_block_hash_directory_path():
    assert extract_block_hash("/cache/abc/de/") is None


# -- extract_model_name tests --


def test_extract_model_name_simple(tmp_path):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "my-model_abcdef012345", "my-model")

    file_path = str(cache_path / "my-model_abcdef012345_r0/abc/de_g0/abcdef0123456789.bin")
    assert extract_model_name(file_path, str(cache_path)) == "my-model"


def test_extract_model_name_hf_style(tmp_path):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "meta-llama_Llama-3.1-8B_fedcba987654", "meta-llama/Llama-3.1-8B")

    file_path = str(cache_path / "meta-llama_Llama-3.1-8B_fedcba987654_r0/abc/de_g0/abcdef0123456789.bin")
    assert extract_model_name(file_path, str(cache_path)) == "meta-llama/Llama-3.1-8B"


def test_extract_model_name_no_rank_suffix():
    assert extract_model_name("/cache/some_dir/abc/de_g0/hash.bin", "/cache") is None


def test_extract_model_name_no_config_json(tmp_path):
    cache_path = tmp_path / "models"
    file_path = str(cache_path / "no-config_aaaaaaaaaaaa_r0/abc/de_g0/hash.bin")
    assert extract_model_name(file_path, str(cache_path)) is None


def test_extract_model_name_too_few_path_components():
    assert extract_model_name("/cache/file.bin", "/cache") is None


def test_extract_model_name_caches_result(tmp_path):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "cached-model_abcdef012345", "cached-model")

    file_a = str(cache_path / "cached-model_abcdef012345_r0/abc/de_g0/aaaaaaaaaaaaaaaa.bin")
    file_b = str(cache_path / "cached-model_abcdef012345_r0/fff/ff_g0/ffffffffffffffff.bin")

    assert extract_model_name(file_a, str(cache_path)) == "cached-model"
    # Delete config.json — second call should still work from cache
    (cache_path / "cached-model_abcdef012345" / "config.json").unlink()
    assert extract_model_name(file_b, str(cache_path)) == "cached-model"


def _expire_model_name_misses(monkeypatch):
    real_monotonic = _deleter.time.monotonic
    monkeypatch.setattr(
        _deleter.time,
        "monotonic",
        lambda: real_monotonic() + _deleter.MODEL_NAME_RETRY_SECONDS + 1,
    )


def test_extract_model_name_retries_after_missing_config(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    file_path = str(cache_path / "late-model_abcdef012345_r0/abc/de_g0/abcdef0123456789.bin")

    assert extract_model_name(file_path, str(cache_path)) is None

    _write_config(cache_path, "late-model_abcdef012345", "late-model")
    # Within the retry window the miss is not re-read.
    assert extract_model_name(file_path, str(cache_path)) is None

    _expire_model_name_misses(monkeypatch)
    assert extract_model_name(file_path, str(cache_path)) == "late-model"


def test_extract_model_name_retries_after_partial_config(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    base_dir = cache_path / "partial-model_abcdef012345"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text('{"model_na')
    file_path = str(cache_path / "partial-model_abcdef012345_r0/abc/de_g0/abcdef0123456789.bin")

    assert extract_model_name(file_path, str(cache_path)) is None

    _write_config(cache_path, "partial-model_abcdef012345", "partial-model")
    _expire_model_name_misses(monkeypatch)
    assert extract_model_name(file_path, str(cache_path)) == "partial-model"
    assert str(base_dir) not in _deleter._model_name_misses


def test_extract_model_name_rejects_non_string_model_name(tmp_path):
    cache_path = tmp_path / "models"
    base_dir = cache_path / "odd-model_abcdef012345"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text("[1, 2, 3]")
    file_path = str(cache_path / "odd-model_abcdef012345_r0/abc/de_g0/abcdef0123456789.bin")

    assert extract_model_name(file_path, str(cache_path)) is None
    assert str(base_dir) not in _deleter._model_name_cache


# -- delete_file_batch event publishing integration --


class FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, item, timeout=None):
        self.items.append(item)


class RecordingPublisher:
    def __init__(self):
        self.calls = []

    def publish_blocks_removed(self, block_hashes, model_name=None):
        self.calls.append((model_name, list(block_hashes)))


class ExplodingPublisher:
    def publish_blocks_removed(self, block_hashes, model_name=None):
        raise RuntimeError("publish failed")


def test_delete_file_batch_publishes_events_grouped_by_model(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "meta-llama_Llama-3.1-8B_aaaaaaaaaaaa", "meta-llama/Llama-3.1-8B")
    _write_config(cache_path, "other-model_bbbbbbbbbbbb", "other-model")

    files = [
        str(cache_path / "meta-llama_Llama-3.1-8B_aaaaaaaaaaaa_r0/abc/de_g0/abcdef0123456789.bin"),
        str(cache_path / "meta-llama_Llama-3.1-8B_aaaaaaaaaaaa_r0/123/45_g0/1234567890abcdef.bin"),
        str(cache_path / "other-model_bbbbbbbbbbbb_r0/fed/cb_g0/fedcba9876543210.bin"),
    ]

    publisher = RecordingPublisher()
    logger = logging.getLogger("test_deleter")
    queue = FakeQueue()

    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (len(paths), 1024, list(paths)))

    delete_file_batch(
        files, False, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )

    assert len(publisher.calls) == 2
    publisher.calls.sort(key=lambda x: x[0])

    model1, hashes1 = publisher.calls[0]
    assert model1 == "meta-llama/Llama-3.1-8B"
    assert len(hashes1) == 2
    assert 0xABCDEF0123456789 in hashes1
    assert 0x1234567890ABCDEF in hashes1

    model2, hashes2 = publisher.calls[1]
    assert model2 == "other-model"
    assert hashes2 == [0xFEDCBA9876543210]


def test_delete_file_batch_no_events_when_publisher_is_none(monkeypatch):
    files = ["/cache/model_aaa_r0/abc/de_g0/abcdef0123456789.bin"]
    queue = FakeQueue()
    logger = logging.getLogger("test_deleter")

    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (1, 512, list(paths)))

    total_deleted, total_freed, _ = delete_file_batch(
        files, False, logger, "P1", 0, 0, None, queue, event_publisher=None, cache_path=None
    )

    assert total_deleted == 1
    assert total_freed == 512


def test_delete_file_batch_no_events_when_nothing_deleted(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "model_aaaaaaaaaaaa", "model")

    files = [str(cache_path / "model_aaaaaaaaaaaa_r0/abc/de_g0/abcdef0123456789.bin")]
    publisher = RecordingPublisher()
    queue = FakeQueue()
    logger = logging.getLogger("test_deleter")

    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (0, 0, []))

    delete_file_batch(
        files, False, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )

    assert publisher.calls == []


def test_delete_file_batch_publish_failure_is_fail_open(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "model_aaaaaaaaaaaa", "model")

    files = [str(cache_path / "model_aaaaaaaaaaaa_r0/abc/de_g0/abcdef0123456789.bin")]
    publisher = ExplodingPublisher()
    queue = FakeQueue()
    logger = logging.getLogger("test_deleter")

    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (1, 512, list(paths)))

    total_deleted, total_freed, _ = delete_file_batch(
        files, False, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )

    assert total_deleted == 1
    assert total_freed == 512


def test_delete_file_batch_skips_unparsable_paths(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "model_aaaaaaaaaaaa", "model")

    files = [
        str(cache_path / "model_aaaaaaaaaaaa_r0/abc/de_g0/abcdef0123456789.bin"),
        "/some/random/file.txt",
        str(cache_path / "model_aaaaaaaaaaaa_r0/no-hash-dir/bad.bin"),
    ]

    publisher = RecordingPublisher()
    queue = FakeQueue()
    logger = logging.getLogger("test_deleter")

    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (len(paths), 1024, list(paths)))

    delete_file_batch(
        files, False, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )

    assert len(publisher.calls) == 1
    model, hashes = publisher.calls[0]
    assert model == "model"
    assert hashes == [0xABCDEF0123456789]


def test_delete_file_batch_no_events_on_dry_run(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    _write_config(cache_path, "model_aaaaaaaaaaaa", "model")

    files = [str(cache_path / "model_aaaaaaaaaaaa_r0/abc/de_g0/abcdef0123456789.bin")]
    publisher = RecordingPublisher()
    queue = FakeQueue()
    logger = logging.getLogger("test_deleter")

    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (len(paths), 0, []))

    total_deleted, total_freed, _ = delete_file_batch(
        files, True, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )

    assert total_deleted == len(files)
    assert publisher.calls == []


# -- deletion-time access-age revalidation --


@pytest.mark.parametrize("dry_run", [False, True])
def test_delete_batch_skips_candidate_refreshed_after_queueing(tmp_path, monkeypatch, dry_run):
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    candidate = tmp_path / "queued.bin"
    candidate.write_bytes(b"warm cache")
    os.utime(candidate, (now - 7200, now - 7200))
    queued_paths = [str(candidate)]
    os.utime(candidate, (now - 1, now - 7200))

    def unexpected_deletion(*args, **kwargs):
        pytest.fail("A refreshed candidate must not be unlinked")

    monkeypatch.setattr(_deleter.os, "unlink", unexpected_deletion)
    assert _deleter.delete_batch(queued_paths, dry_run, logging.getLogger("test")) == (0, 0, [])
    assert candidate.read_bytes() == b"warm cache"


@pytest.mark.parametrize(
    "age_seconds,threshold_minutes,deleted", [(3599, 60, False), (3600, 60, True), (5400, 120, False), (1, 0, True)]
)
def test_delete_batch_honors_configured_age(tmp_path, monkeypatch, age_seconds, threshold_minutes, deleted):
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    candidate = tmp_path / "candidate.bin"
    candidate.write_bytes(b"cache")
    os.utime(candidate, (now - age_seconds, now - age_seconds))

    result = _deleter.delete_batch(
        [str(candidate)],
        False,
        logging.getLogger("test"),
        file_access_time_threshold_minutes=threshold_minutes,
    )

    assert result == ((1, 5, [str(candidate)]) if deleted else (0, 0, []))
    assert candidate.exists() is not deleted


@pytest.mark.parametrize("check_access_time,deleted", [(True, False), (False, True)])
def test_delete_batch_can_skip_the_access_age_check(tmp_path, monkeypatch, check_access_time, deleted):
    """check_access_time=False is for callers with their own eligibility rule.

    Temp-file cleanup decides on modification age against its own threshold,
    which is independent of the cache-access threshold: a file touched 40
    minutes ago must still be removable under a 30-minute temp threshold even
    though the 60-minute access guard would call it hot.
    """
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    candidate = tmp_path / "0000000000000001.bin_7.tmp"
    candidate.write_bytes(b"cache")
    os.utime(candidate, (now - 2400, now - 2400))

    result = _deleter.delete_batch(
        [str(candidate)],
        False,
        logging.getLogger("test"),
        file_access_time_threshold_minutes=60,
        check_access_time=check_access_time,
    )

    assert result == ((1, 5, [str(candidate)]) if deleted else (0, 0, []))
    assert candidate.exists() is not deleted


def test_mixed_batch_only_reports_cold_files_to_events_and_folder_cleaner(tmp_path, monkeypatch, caplog):
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    cache = tmp_path / "models"
    _write_config(cache, "model_aaaaaaaaaaaa", "model")
    directory = cache / "model_aaaaaaaaaaaa_r0" / "abc" / "de_g0"
    directory.mkdir(parents=True)
    cold = directory / "0000000000000001.bin"
    hot = directory / "0000000000000002.bin"
    for path, age in [(cold, 7200), (hot, 10)]:
        path.write_bytes(b"cache")
        os.utime(path, (now - age, now - age))
    publisher, results = RecordingPublisher(), FakeQueue()
    folders = types.SimpleNamespace(items=[])
    folders.put_nowait = folders.items.append

    caplog.set_level(logging.INFO)
    deleted, freed, _ = delete_file_batch(
        [str(cold), str(hot), str(directory / "missing.bin")],
        False,
        logging.getLogger("test"),
        "P1",
        0,
        0,
        None,
        results,
        folder_queue=folders,
        event_publisher=publisher,
        cache_path=str(cache),
    )

    assert (deleted, freed) == (1, 5)
    assert hot.exists() and not cold.exists()
    assert publisher.calls == [("model", [1])]
    assert folders.items == [str(directory)]
    assert results.items == [("progress", 1, 5)]
    assert "Skipped 1 recently accessed candidates in deletion batch" in caplog.text


def test_partial_delete_failure_reports_the_files_it_removed(tmp_path, monkeypatch):
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    cache = tmp_path / "models"
    _write_config(cache, "model_aaaaaaaaaaaa", "model")
    directory = cache / "model_aaaaaaaaaaaa_r0" / "abc" / "de_g0"
    directory.mkdir(parents=True)
    removable = directory / "0000000000000001.bin"
    removable.write_bytes(b"cache")
    # os.unlink cannot remove a directory, so one path of the batch fails
    # while the other is removed.
    stuck = directory / "0000000000000002.bin"
    stuck.mkdir()
    for path in (removable, stuck):
        os.utime(path, (now - 7200, now - 7200))
    publisher, results = RecordingPublisher(), FakeQueue()
    folders = types.SimpleNamespace(items=[])
    folders.put_nowait = folders.items.append

    deleted, freed, _ = delete_file_batch(
        [str(removable), str(stuck)],
        False,
        logging.getLogger("test"),
        "P1",
        0,
        0,
        None,
        results,
        folder_queue=folders,
        event_publisher=publisher,
        cache_path=str(cache),
    )

    assert not removable.exists() and stuck.exists()
    assert (deleted, freed) == (1, 5)
    assert publisher.calls == [("model", [1])]
    assert folders.items == [str(directory)]
    assert results.items == [("progress", 1, 5)]


@pytest.mark.parametrize("flush", ["full", "partial", "shutdown"])
def test_deleter_process_passes_threshold_and_watch_on_every_flush(tmp_path, monkeypatch, flush):
    from utils.stall import OpWatch

    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    # Under the configured 120 minutes one file is hot, though it is cold under the default 60.
    hot, cold = tmp_path / "hot.bin", tmp_path / "cold.bin"
    for path, age in [(hot, 5400), (cold, 9000)]:
        path.write_bytes(b"cache")
        os.utime(path, (now - age, now - age))
    shutdown, deletion = threading.Event(), threading.Event()
    deletion.set()
    candidates = [str(hot), str(cold)]

    class CandidateQueue:
        def get(self, timeout=None):
            if len(candidates) == 1:
                shutdown.set()
            return candidates.pop(0)

        def empty(self):
            return flush == "partial" and not candidates

    results, watch = FakeQueue(), OpWatch()
    _deleter.deleter_process(
        1,
        tmp_path,
        {
            "deletion_batch_size": 2 if flush == "full" else 100,
            "dry_run": False,
            "file_access_time_threshold_minutes": 120,
        },
        deletion,
        CandidateQueue(),
        results,
        shutdown,
        op_watch=watch,
    )

    assert hot.exists() and not cold.exists()
    assert results.items == [("progress", 1, 5), ("done", 1, 5)]
    assert watch.path() == str(cold) and watch.progress() == 1


# -- extract_block_hash: connector file names carry the full block hash --


_PUBLISHER_PATH = PVC_ROOT.parent / "llmd_fs_backend" / "llmd_fs_backend" / "event_publisher.py"


def _load_publisher():
    """Load the real event_publisher.py with msgpack/zmq stubbed.

    The evictor CI installs neither; the module only needs them for sockets and
    serialisation, which these tests replace.
    """
    stubs = {
        "msgpack": types.SimpleNamespace(packb=lambda obj, **kw: obj),
        "zmq": types.SimpleNamespace(),
    }
    sentinel = object()
    saved = {n: sys.modules.get(n, sentinel) for n in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("_real_event_publisher", _PUBLISHER_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for n, prev in saved.items():
            if prev is sentinel:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = prev
    return mod


_publisher = _load_publisher()


def _connector_path(cache: str, block_hash: bytes, group: int = 0) -> str:
    """Path as FileMapper.get_file_name builds it: <base>_r0/<hhh>/<hh>_g<idx>/<hex>.bin"""
    h = block_hash.hex()
    return f"{cache}/m_abc123def456_r0/{h[:3]}/{h[3:5]}_g{group}/{h}.bin"


@pytest.mark.parametrize("n_bytes", [8, 16, 32], ids=["legacy16", "xxhash32", "sha256_64"])
def test_extract_block_hash_matches_stored_event_hash(n_bytes):
    """Round trip: evictor's removed value == publisher's stored value (property test)."""
    rng = random.Random(1234 + n_bytes)
    for _ in range(500):
        raw = rng.randbytes(n_bytes)
        extracted = extract_block_hash(_connector_path("/cache", raw))
        assert extracted is not None
        assert _publisher._hash_to_uint64(extracted) == _publisher._hash_to_uint64(raw)
        assert _publisher._hash_to_uint64(raw) == int(raw.hex()[-16:], 16)


def test_extract_block_hash_real_sized_filenames():
    sha = "0123456789abcdef" * 4
    assert extract_block_hash(f"/c/m_r0/012/34_g0/{sha}.bin") & ((1 << 64) - 1) == 0x0123456789ABCDEF
    xx = "00000000000000ff" + "ffffffffffffff00"
    assert extract_block_hash(f"/c/m_r0/000/00_g0/{xx}.bin") & ((1 << 64) - 1) == 0xFFFFFFFFFFFFFF00


@pytest.mark.parametrize(
    "name",
    [
        "a" * 15 + ".bin",  # odd length
        "a" * 17 + ".bin",
        "a" * 63 + ".bin",
        "a" * 32 + ".bin_12345.tmp",  # in-flight vLLM temp file
        "0x" + "a" * 14 + ".bin",  # int() would accept the 0x prefix
        "a" * 8 + "_" + "a" * 7 + ".bin",  # int() would accept underscores
        "+" + "a" * 15 + ".bin",
        " " + "a" * 15 + ".bin",
        "z" * 64 + ".bin",
        ".bin",
    ],
)
def test_extract_block_hash_rejects_malformed(name):
    assert extract_block_hash(f"/c/m_r0/aaa/aa_g0/{name}") is None


def test_delete_file_batch_publishes_same_hashes_as_stored(tmp_path, monkeypatch):
    """End to end: BlockStored hashes == BlockRemoved hashes for 64/32/16 char files."""
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    cache = tmp_path / "cache"
    (cache / "m_abc123def456").mkdir(parents=True)
    (cache / "m_abc123def456" / "config.json").write_text(json.dumps({"model_name": "org/m"}))
    rng = random.Random(7)
    raws = [rng.randbytes(n) for n in (32, 32, 16, 8)]
    paths = []
    for raw in raws:
        p = Path(_connector_path(str(cache), raw))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        # Event publication is tested with cold files eligible for deletion.
        os.utime(p, (now - 7200, now - 7200))
        paths.append(str(p))

    pub = object.__new__(_publisher.StorageEventPublisher)
    pub._medium = _publisher.StorageMedium.SHARED_STORAGE
    sent = []
    pub._send_batch = lambda events, topic=None: sent.append((events, topic))

    pub.publish_blocks_stored(raws)
    delete_file_batch(
        paths,
        False,
        logging.getLogger("t"),
        "P0",
        0,
        0,
        None,
        types.SimpleNamespace(put=lambda *a, **k: None),
        event_publisher=pub,
        cache_path=cache,
    )
    stored, removed = sent[0][0][0], sent[1][0][0]
    assert removed[0] == "BlockRemoved"
    assert sorted(removed[1]) == sorted(stored[1])
    assert sent[1][1] == "kv@SHARED_STORAGE@org/m"


def test_delete_batch_reports_only_files_actually_deleted(tmp_path, monkeypatch):
    now = 2_000_000_000.0
    monkeypatch.setattr(_deleter.time, "time", lambda: now)
    files = []
    for name in ("a.bin", "b.bin", "c.bin"):
        p = tmp_path / name
        p.write_bytes(b"12345")
        os.utime(p, (now - 7200, now - 7200))
        files.append(str(p))
    real_unlink = os.unlink

    def flaky_unlink(path, *args, **kwargs):
        if path.endswith("b.bin"):
            raise PermissionError("denied")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(_deleter.os, "unlink", flaky_unlink)
    deleted, freed, paths = _deleter.delete_batch(files, False, logging.getLogger("test"))
    assert (deleted, freed) == (2, 10)
    assert sorted(os.path.basename(p) for p in paths) == ["a.bin", "c.bin"]
    assert os.path.exists(files[1])


def test_delete_file_batch_publishes_after_config_becomes_readable(tmp_path, monkeypatch):
    cache_path = tmp_path / "models"
    first = [str(cache_path / "late-model_abcdef012345_r0/abc/de_g0/abcdef0123456789.bin")]
    second = [str(cache_path / "late-model_abcdef012345_r0/123/45_g0/1234567890abcdef.bin")]

    publisher = RecordingPublisher()
    logger = logging.getLogger("test_deleter")
    queue = FakeQueue()
    monkeypatch.setattr(_deleter, "delete_batch", lambda paths, dry, log, **kwargs: (len(paths), 1024, list(paths)))

    # config.json is not readable yet: no event can be attributed to a model.
    delete_file_batch(
        first, False, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )
    assert publisher.calls == []

    _write_config(cache_path, "late-model_abcdef012345", "late-model")
    _expire_model_name_misses(monkeypatch)

    delete_file_batch(
        second, False, logger, "P1", 0, 0, None, queue, event_publisher=publisher, cache_path=str(cache_path)
    )
    assert publisher.calls == [("late-model", [0x1234567890ABCDEF])]


# -- stall watch tests --


def _cold_file(path: Path) -> str:
    path.write_bytes(b"x")
    os.utime(path, (1, 1))
    return str(path)


def test_delete_batch_records_each_call_on_op_watch(tmp_path):
    from utils.stall import OpWatch

    watch = OpWatch()
    paths = [_cold_file(tmp_path / "a.bin"), _cold_file(tmp_path / "b.bin")]

    deleted, _, _ = _deleter.delete_batch(paths, False, logging.getLogger("test"), op_watch=watch)

    assert deleted == 2
    assert watch.progress() == 2
    assert watch.stalled_for(1e12) == 0


def test_only_deleted_files_count_as_progress(tmp_path, monkeypatch):
    from utils.stall import OpWatch

    def failing_unlink(path):
        raise OSError("I/O error")

    path = _cold_file(tmp_path / "a.bin")
    watch = OpWatch()
    with monkeypatch.context() as patch:
        patch.setattr(_deleter.os, "unlink", failing_unlink)
        _deleter.delete_batch([path], False, logging.getLogger("test"), op_watch=watch)
    assert watch.progress() == 0

    # A dry run deletes nothing, so there a file it would delete counts.
    _deleter.delete_batch([path], True, logging.getLogger("test"), op_watch=watch)
    assert watch.progress() == 1


def test_op_watch_shows_the_path_of_a_blocked_unlink(tmp_path, monkeypatch):
    from utils.stall import OpWatch

    watch = OpWatch()
    path = _cold_file(tmp_path / "stuck.bin")
    entered, release = threading.Event(), threading.Event()
    real_unlink = os.unlink

    def blocking_unlink(p):
        entered.set()
        release.wait(10)
        real_unlink(p)

    monkeypatch.setattr(_deleter.os, "unlink", blocking_unlink)
    worker = threading.Thread(
        target=_deleter.delete_batch,
        args=([path], False, logging.getLogger("test")),
        kwargs={"op_watch": watch},
    )
    worker.start()
    try:
        assert entered.wait(10)
        assert watch.path() == path
        assert watch.stalled_for(1e12) > 0
    finally:
        release.set()
        worker.join(10)
    assert watch.stalled_for(1e12) == 0
    assert not os.path.exists(path)
