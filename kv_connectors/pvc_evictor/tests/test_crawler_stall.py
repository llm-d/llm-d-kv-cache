"""Tests for crawler stall detection."""

import logging
import multiprocessing
import os
import pickle
import queue
import select
import signal
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processes import crawler  # noqa: E402
from utils.pipe_queue import BoundedPipeQueue, PipeQueue  # noqa: E402
from utils.stall import OpWatch, StallGuard  # noqa: E402

# More paths than a pipe holds by default. The evictor enlarges its pipes only on Linux.
FILES = 1500 if sys.platform == "linux" else 40


def _config(maxsize):
    return {
        "file_queue_min_size": maxsize,
        "file_queue_maxsize": maxsize,
        "file_access_time_threshold_minutes": 60,
        "dir_cleanup_ttl_seconds": 1.0,
    }


def _cold_file(cache, folder, name):
    parent = cache / "model_r0" / "abc" / folder
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / name
    path.write_bytes(b"x")
    os.utime(path, (1, 1))
    return str(path)


def test_every_filesystem_call_is_watched_and_a_finished_sweep_is_progress(tmp_path, monkeypatch):
    watch, calls, unwatched, progress, followed = OpWatch(), set(), [], set(), []

    def on_call(name, path):
        calls.add(name)
        if watch.stalled_for(time.monotonic() + 1) <= 0 or watch.path() != str(path):
            unwatched.append((name, str(path)))
        progress.add(watch.progress())

    class Entry:
        """Tells its type only after a stat, as on some network filesystems."""

        def __init__(self, folder, entry):
            self.folder, self.entry, self.name, self.path = folder, entry, entry.name, entry.path
            self.type_known = False

        def _type(self, is_type):
            if not self.type_known:
                on_call("type", self.folder)
                self.type_known = True
            return is_type()

        def is_dir(self, follow_symlinks=True):
            if follow_symlinks and self.entry.is_symlink():
                followed.append(self.path)
            return self._type(lambda: self.entry.is_dir(follow_symlinks=follow_symlinks))

        def is_file(self, follow_symlinks=True):
            return self._type(lambda: self.entry.is_file(follow_symlinks=follow_symlinks))

    class Entries:
        def __init__(self, path):
            on_call("scandir", path)
            self.path, self.entries = path, os.scandir(path)

        def __iter__(self):
            return self

        def __next__(self):
            on_call("next", self.path)
            return Entry(self.path, next(self.entries))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.entries.close()

    path = _cold_file(tmp_path, "00_g0", "a.bin")
    (tmp_path / "model_r0" / "def").mkdir()  # empty, so its age is checked
    (tmp_path / "link").symlink_to(tmp_path)  # may lead to another filesystem, so it is not followed
    recording_os = types.SimpleNamespace(
        DirEntry=os.DirEntry,
        scandir=Entries,
        lstat=lambda p: on_call("lstat", p) or os.lstat(p),
        path=types.SimpleNamespace(exists=lambda p: on_call("exists", p) or os.path.exists(p)),
    )
    monkeypatch.setattr(crawler, "os", recording_os)
    monkeypatch.setattr(crawler, "setup_logging", lambda *_: None)
    files, shutdown = queue.Queue(), threading.Event()
    monkeypatch.setattr(crawler, "wait_before_rescan", lambda *_: shutdown.set())

    crawler.crawler_process(
        0, (0, 15), tmp_path, _config(10), threading.Event(), files, queue.Queue(), shutdown, None, watch
    )

    assert unwatched == [] and followed == []
    assert calls == {"exists", "scandir", "next", "type", "lstat"}
    assert files.get_nowait() == path
    assert progress == {0} and watch.progress() == 1


def test_path_too_long_for_the_queue_is_skipped(tmp_path, monkeypatch):
    folder = tmp_path
    while (left := select.PIPE_BUF - len(str(folder)) - len("/model_r0/abc/00_g0/")) > 250:
        folder = folder / ("d" * min(200, left - 40))
    long_path = _cold_file(folder, "00_g0", "a" * (left - 10) + ".bin")
    path = _cold_file(tmp_path, "00_g0", "a.bin")
    files, shutdown = BoundedPipeQueue(10, writers=1), threading.Event()
    monkeypatch.setattr(crawler, "setup_logging", lambda *_: None)
    monkeypatch.setattr(crawler, "wait_before_rescan", lambda *_: shutdown.set())

    crawler.crawler_process(0, (0, 15), tmp_path, _config(10), threading.Event(), files, queue.Queue(), shutdown)

    assert len(long_path) < select.PIPE_BUF < len(pickle.dumps(long_path))
    assert files.get(timeout=0) == path and files.empty()
    assert shutdown.is_set()  # the sweep went on to its end


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs fork")
def test_replacement_crawler_reaches_the_deleter(tmp_path, monkeypatch):
    """A crawler hangs in scandir while nobody reads the paths it queued, as on a hung PVC."""
    ctx = multiprocessing.get_context("fork")
    deletion, shutdown, hung = ctx.Event(), ctx.Event(), ctx.Event()
    deletion.set()
    hung.set()
    files, results, watch = BoundedPipeQueue(FILES + 10, writers=2), PipeQueue(), OpWatch(ctx)
    scandir = os.scandir

    def hanging_scandir(path):
        if hung.is_set() and files.qsize() >= FILES:  # the second sweep, with every path unread
            time.sleep(60)
        return scandir(path)

    monkeypatch.setattr(crawler.os, "scandir", hanging_scandir)
    expected = {_cold_file(tmp_path, "00_g0", f"{i:064x}.bin") for i in range(FILES)}

    def start():
        args = (0, (0, 15), tmp_path, _config(FILES + 10), deletion, files.writer(0), results, shutdown, None, watch)
        process = ctx.Process(target=crawler.crawler_process, args=args)
        process.start()
        return process

    def drain():
        paths = []
        with pytest.raises(queue.Empty):
            while True:
                paths.append(files.get(timeout=0))
        return paths

    worker = replacement = start()
    try:
        deadline = time.monotonic() + 30
        while watch.stalled_for(time.monotonic()) < 0.2:
            assert time.monotonic() < deadline, "the crawler never got stuck"
            time.sleep(0.01)
        assert files.qsize() == FILES

        guard = StallGuard("Crawler P1", watch, 0.1, logging.getLogger("test"))
        hung.clear()
        replacement = guard.check(worker, start)
        assert worker.exitcode == -signal.SIGKILL and replacement is not worker

        files.writer(1).put("/kv/from-another-crawler", timeout=10)  # no lock was left
        assert expected | {"/kv/from-another-crawler"} <= set(drain())
        expected.add(_cold_file(tmp_path, "01_g0", "after.bin"))
        while files.get(timeout=30) != str(tmp_path / "model_r0" / "abc" / "01_g0" / "after.bin"):
            pass

        shutdown.set()
        replacement.join(10)
        assert replacement.exitcode == 0
        drain()
        assert files.qsize() == 0
    finally:
        for process in (worker, replacement):
            process.kill()
            process.join(10)
