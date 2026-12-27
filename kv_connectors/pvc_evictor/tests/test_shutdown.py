"""A child process must exit on shutdown even if nobody reads what it queued."""

import multiprocessing
import os
import time

import pytest
from processes.crawler import crawler_process
from processes.deleter import deleter_process

# More paths than a pipe buffers, so the queue's feeder thread cannot flush them.
ITEMS = 1500

CONFIG = {
    "file_queue_min_size": ITEMS,
    "file_queue_maxsize": ITEMS,
    "file_access_time_threshold_minutes": 60,
    "deletion_batch_size": 100,
    "dry_run": False,
}


def _cold_files(root, count, per_dir):
    for i in range(count):
        parent = root / "model_r0" / "abc" / f"{i // per_dir:04d}_g0"
        parent.mkdir(parents=True, exist_ok=True)
        path = parent / f"{i:064x}.bin"
        path.write_bytes(b"x")
        os.utime(path, (1, 1))


def _assert_exits_on_shutdown(process, filled, shutdown_event, feed=(), into=None):
    process.start()
    try:
        for item in feed:  # after start(), so that fork sees no feeder thread
            into.put(item)
        deadline = time.monotonic() + 30
        while not filled.full():
            assert time.monotonic() < deadline, "queue never filled"
            time.sleep(0.05)
        shutdown_event.set()
        process.join(10)
        assert not process.is_alive(), "still running after shutdown"
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


@pytest.mark.parametrize("unread", ["files", "folders"])
def test_crawler_exits_with_unread_queue(tmp_path, unread):
    deletion, shutdown = multiprocessing.Event(), multiprocessing.Event()
    files = multiprocessing.Queue(maxsize=ITEMS)
    folders = multiprocessing.Queue(maxsize=ITEMS)
    results = multiprocessing.Queue()  # must outlive start() under spawn
    if unread == "files":
        _cold_files(tmp_path, ITEMS, per_dir=ITEMS)
        deletion.set()
    else:
        for i in range(ITEMS):
            (tmp_path / "model_r0" / "abc" / f"{i:04d}_g0").mkdir(parents=True)

    process = multiprocessing.Process(
        target=crawler_process,
        args=(0, (0, 15), tmp_path, CONFIG, deletion, files, results, shutdown, folders),
    )
    _assert_exits_on_shutdown(process, files if unread == "files" else folders, shutdown)


def test_deleter_exits_with_unread_folder_queue(tmp_path):
    deletion, shutdown = multiprocessing.Event(), multiprocessing.Event()
    deletion.set()
    files = multiprocessing.Queue()
    folders = multiprocessing.Queue(maxsize=ITEMS)
    results = multiprocessing.Queue()
    _cold_files(tmp_path, ITEMS, per_dir=1)
    files.cancel_join_thread()  # a failing deleter must not hang pytest too
    process = multiprocessing.Process(
        target=deleter_process,
        args=(1, tmp_path, CONFIG, deletion, files, results, shutdown, folders),
    )
    _assert_exits_on_shutdown(process, folders, shutdown, map(str, tmp_path.rglob("*.bin")), files)
