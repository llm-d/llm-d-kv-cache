"""BlockRemoved events of blocks whose model name is not known yet when they are deleted."""

import errno
import json
import logging
import os
import queue
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from processes import deleter

LOG = logging.getLogger("test")
MODEL = "org/model"


class Publisher:
    def __init__(self, on_publish=lambda: None):
        self.calls = []
        self.on_publish = on_publish

    def publish_blocks_removed(self, block_hashes, model_name=None):
        self.calls.append((model_name, list(block_hashes)))
        self.on_publish()


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    names = ("_model_name_cache", "_model_name_misses", "_model_name_reads", "_unsent_removals", "_unsent_logged_at")
    for name in names:
        monkeypatch.setattr(deleter, name, {})
    monkeypatch.setattr(deleter, "MODEL_NAME_RETRY_SECONDS", 0.0)


@pytest.fixture
def config(tmp_path) -> Path:
    base_dir = tmp_path / "model_abcdef012345"
    base_dir.mkdir()
    return base_dir / "config.json"


def _store(cache: Path, block_hash: int) -> str:
    path = cache / "model_abcdef012345_r0" / "abc" / "de_g0" / f"{block_hash:016x}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"kv")
    os.utime(path, (1, 1))
    return str(path)


def _delete(cache: Path, publisher: Publisher, *block_hashes: int) -> None:
    paths = [_store(cache, h) for h in block_hashes]
    deleter.delete_file_batch(
        paths, False, LOG, "P1", 0, 0, None, queue.Queue(), event_publisher=publisher, cache_path=str(cache)
    )
    assert not any(map(os.path.exists, paths))


def _name_model(config: Path) -> None:
    config.write_text(json.dumps({"model_name": MODEL}))


def test_deletion_goes_on_while_the_config_read_hangs(tmp_path, config, monkeypatch):
    monkeypatch.setattr(deleter, "MODEL_NAME_READ_TIMEOUT_SECONDS", 0.5)
    os.mkfifo(config)  # its reader blocks until somebody writes, like a read on an unhealthy PVC
    publisher = Publisher()

    _delete(tmp_path, publisher, 1)
    started = time.monotonic()
    _delete(tmp_path, publisher, 2)
    deleter.send_unsent_removals(publisher, LOG)
    assert time.monotonic() - started < 0.5, "only the first call waits for the read"
    assert publisher.calls == []

    _name_model(config)
    deleter._model_name_reads[str(config.parent)].join(5)
    deleter.send_unsent_removals(publisher, LOG)
    assert publisher.calls == [(MODEL, [1, 2])]
    assert not deleter._unsent_removals


def test_late_events_leave_out_blocks_stored_again(tmp_path, config):
    publisher = Publisher()
    _delete(tmp_path, publisher, 1, 2)
    _store(tmp_path, 1)

    _name_model(config)
    deleter.send_unsent_removals(publisher, LOG)
    assert publisher.calls == [(MODEL, [2])]


def test_the_oldest_events_are_dropped_and_the_rest_goes_out_in_batches(tmp_path, config, monkeypatch, caplog):
    monkeypatch.setattr(deleter, "MAX_UNSENT_REMOVALS", 3)
    monkeypatch.setattr(deleter, "UNSENT_REMOVALS_BATCH", 2)
    publisher = Publisher()
    _delete(tmp_path, publisher, 1, 2, 3)
    _delete(tmp_path, publisher, 4)
    assert [r.levelname for r in caplog.records] == ["WARNING"], "one line a minute, not one per batch"

    _name_model(config)
    deleter.send_unsent_removals(publisher, LOG)
    deleter.send_unsent_removals(publisher, LOG)
    assert publisher.calls == [(MODEL, [2, 3]), (MODEL, [4])]


def test_late_events_wait_while_a_file_cannot_be_checked(tmp_path, config, monkeypatch):
    publisher = Publisher()
    _delete(tmp_path, publisher, 1, 2)
    stored_again, stat = _store(tmp_path, 1), os.stat

    def failing_stat(path, *args, **kwargs):
        if path == stored_again:
            raise OSError(errno.EIO, "Input/output error")
        return stat(path, *args, **kwargs)

    _name_model(config)
    with monkeypatch.context() as unhealthy:
        unhealthy.setattr(os, "stat", failing_stat)
        deleter.send_unsent_removals(publisher, LOG)
    assert publisher.calls == [(MODEL, [2])]
    assert list(deleter._unsent_removals[str(config.parent)]) == [stored_again]

    deleter.send_unsent_removals(publisher, LOG)
    assert publisher.calls == [(MODEL, [2])]
    assert not deleter._unsent_removals


def _run_deleter(cache, monkeypatch, publisher, deletion, paths, shutdown, batch_size) -> None:
    backend = types.ModuleType("llmd_fs_backend.event_publisher")
    backend.StorageEventPublisher = lambda **_: publisher
    backend.StorageMedium = types.SimpleNamespace(SHARED_STORAGE="SHARED_STORAGE")
    monkeypatch.setitem(sys.modules, "llmd_fs_backend", types.ModuleType("llmd_fs_backend"))
    monkeypatch.setitem(sys.modules, "llmd_fs_backend.event_publisher", backend)
    monkeypatch.setattr(deleter, "setup_logging", lambda *_: None)
    timeout = threading.Timer(10, shutdown.set)
    timeout.start()
    settings = {
        "deletion_batch_size": batch_size,
        "dry_run": False,
        "file_access_time_threshold_minutes": 0.0,
        "storage_events_endpoint": "tcp://*:5559",
    }
    deleter.deleter_process(1, cache, settings, deletion, paths, queue.Queue(), shutdown)
    timeout.cancel()


@pytest.mark.parametrize("deletion_stays_on", [True, False])
def test_the_deleter_loop_sends_late_events(tmp_path, config, monkeypatch, deletion_stays_on):
    deletion, shutdown, paths = threading.Event(), threading.Event(), queue.Queue()
    publisher = Publisher(on_publish=shutdown.set)
    block = _store(tmp_path, 1)
    paths.put(block)
    deletion.set()

    def name_model_after_the_deletion():
        while os.path.exists(block):
            time.sleep(0.01)
        if not deletion_stays_on:
            deletion.clear()
        _name_model(config)

    threading.Thread(target=name_model_after_the_deletion, daemon=True).start()
    _run_deleter(tmp_path, monkeypatch, publisher, deletion, paths, shutdown, batch_size=1)
    assert publisher.calls == [(MODEL, [1])]


def test_late_events_are_sent_once_per_deletion_batch(tmp_path, config, monkeypatch):
    deletion, shutdown, paths = threading.Event(), threading.Event(), queue.Queue()
    deletion.set()
    _name_model(config)
    for block_hash in range(30):
        paths.put(_store(tmp_path, block_hash))
    publisher = Publisher(on_publish=lambda: len(publisher.calls) == 3 and shutdown.set())
    passes = []
    monkeypatch.setattr(deleter, "send_unsent_removals", lambda *_: passes.append(len(publisher.calls)))
    _run_deleter(tmp_path, monkeypatch, publisher, deletion, paths, shutdown, batch_size=10)
    assert passes == [0, 1, 2]
