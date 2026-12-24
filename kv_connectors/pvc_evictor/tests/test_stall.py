"""Tests for deleter stall detection."""

import logging
import multiprocessing
import os
import queue
import signal
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processes import deleter  # noqa: E402
from utils.pipe_queue import PipeQueue  # noqa: E402
from utils.stall import OpWatch, StallGuard, watched  # noqa: E402

TIMEOUT = 300.0


class FakeProcess:
    """A worker that exits on SIGKILL, or never exits when stuck in the kernel."""

    def __init__(self, unkillable=False):
        self.alive = True
        self.unkillable = unkillable
        self.signals = []

    def is_alive(self):
        return self.alive

    def kill(self):
        self.signals.append("KILL")
        self.alive = self.alive and self.unkillable

    def join(self, timeout=None):
        pass


class Starter:
    def __init__(self):
        self.started = []

    def __call__(self):
        process = FakeProcess()
        self.started.append(process)
        return process


def stalled_now(watch):
    """A clock reading just past the timeout for the call in progress."""
    return time.monotonic() + TIMEOUT + 1


def new_guard(watch, timeout=TIMEOUT):
    return StallGuard("Deleter", watch, timeout, logging.getLogger("test"), join_timeout=0)


def test_idle_worker_is_not_replaced():
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(), Starter()

    assert guard.check(process, start, now=time.monotonic() + 10 * TIMEOUT) is process
    assert start.started == []


def test_stalled_worker_replaced_once_after_it_exits():
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(), Starter()
    watch.begin("/kv/a.bin")

    assert guard.check(process, start, now=time.monotonic() + TIMEOUT - 1) is process
    replacement = guard.check(process, start, now=stalled_now(watch))

    assert process.signals == ["KILL"]
    assert replacement is start.started[0]
    assert not guard.unhealthy
    assert watch.stalled_for(time.monotonic()) == 0

    # The replacement deletes a file, so a later stall gets its own restart.
    watch.advance()
    watch.begin("/kv/c.bin")
    assert guard.check(replacement, start, now=stalled_now(watch)) is start.started[1]


def test_persistent_stall_reports_unhealthy_without_respawn(caplog):
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(), Starter()
    watch.begin("/kv/a.bin")
    replacement = guard.check(process, start, now=stalled_now(watch))

    # stat works again, unlink still hangs: a call that returned is no progress.
    for _ in range(3):
        watched(watch, "/kv/b.bin", lambda _: None)
        assert guard.check(replacement, start) is replacement
        watch.begin("/kv/b.bin")
        assert guard.check(replacement, start, now=stalled_now(watch)) is replacement
    assert guard.unhealthy
    assert len(start.started) == 1
    assert replacement.signals == []
    assert caplog.text.count("Deleter is unhealthy: its replacement stalled") == 1 and "/kv/b.bin" in caplog.text

    # Monitoring continues: the first deleted file is logged as a recovery.
    with caplog.at_level(logging.INFO):
        watch.end()
        guard.check(replacement, start)
        assert "recovered" not in caplog.text
        watch.advance()
        guard.check(replacement, start)
    assert not guard.unhealthy
    assert "recovered" in caplog.text


def test_worker_that_exits_long_after_sigkill_counts_as_restarted(caplog):
    caplog.set_level(logging.INFO)
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(unkillable=True), Starter()
    watch.begin("/kv/a.bin")

    for _ in range(3):
        assert guard.check(process, start, now=stalled_now(watch)) is process
    assert process.signals == ["KILL"]
    assert guard.unhealthy and caplog.text.count("Deleter is unhealthy: it did not exit") == 1

    # It exits after the join, so the main loop finds it dead and starts the next one.
    process.alive = False
    watch.clear()
    replacement = start()
    watch.begin("/kv/b.bin")
    assert guard.check(replacement, start, now=stalled_now(watch)) is replacement
    assert len(start.started) == 1 and replacement.signals == []
    assert "recovered" not in caplog.text

    watch.advance()
    guard.check(replacement, start)
    assert not guard.unhealthy and "recovered" in caplog.text


def test_worker_whose_call_returns_after_the_check_is_kept(monkeypatch):
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(), Starter()
    watch.begin("/kv/a.bin")
    # The guard reads the path once the call counts as stalled: the call returns right then.
    monkeypatch.setattr(watch, "path", lambda: watch.end() or "/kv/a.bin")

    assert guard.check(process, start, now=stalled_now(watch)) is process
    assert process.signals == [] and start.started == []

    # The worker goes on, and its next stall is still caught.
    monkeypatch.undo()
    watch.begin("/kv/b.bin")
    assert guard.check(process, start, now=stalled_now(watch)) is start.started[0]


def test_zero_timeout_disables_the_check():
    watch = OpWatch()
    guard = new_guard(watch, timeout=0)
    process, start = FakeProcess(), Starter()
    watch.begin("/kv/a.bin")

    assert guard.check(process, start, now=stalled_now(watch)) is process
    assert process.signals == []


def _blocked_call(watch):
    # Like the evictor's handler inherited over fork, SIGTERM does not stop the worker.
    signal.signal(signal.SIGTERM, lambda *_: None)
    watched(watch, "/kv/stuck.bin", lambda _: time.sleep(60))


def _one_call(watch):
    watched(watch, "/kv/ok.bin", lambda _: None)
    watch.advance()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs fork")
def test_real_worker_stalled_in_a_call_is_replaced():
    ctx = multiprocessing.get_context("fork")
    watch = OpWatch(ctx)
    guard = new_guard(watch, timeout=1.0)
    guard.join_timeout = 5.0
    worker = ctx.Process(target=_blocked_call, args=(watch,))
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while watch.stalled_for(time.monotonic()) == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert watch.path() == "/kv/stuck.bin"

        def start():
            replacement = ctx.Process(target=_one_call, args=(watch,))
            replacement.start()
            return replacement

        replacement = guard.check(worker, start, now=time.monotonic() + 2)
        replacement.join(5)
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(5)

    assert worker.exitcode == -signal.SIGKILL
    assert replacement is not worker and replacement.exitcode == 0
    assert watch.progress() == 1
    assert not guard.unhealthy


DELETER_CONFIG = {"deletion_batch_size": 100, "dry_run": False, "file_access_time_threshold_minutes": 60}


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs fork")
def test_replacement_reaches_the_folder_cleaner(tmp_path, monkeypatch):
    """The deleter stalls while nobody reads the folders it offered, as on a hung PVC."""
    real_unlink = os.unlink

    def unlink(path):
        if path.endswith("stuck.bin"):
            time.sleep(60)
        real_unlink(path)

    def cold_file(folder, name):
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / name
        path.write_bytes(b"x")
        os.utime(path, (1, 1))
        return str(path)

    monkeypatch.setattr(deleter.os, "unlink", unlink)
    ctx = multiprocessing.get_context("fork")
    deletion, shutdown = ctx.Event(), ctx.Event()
    deletion.set()
    files, results, folders, watch = ctx.SimpleQueue(), PipeQueue(), PipeQueue(), OpWatch(ctx)
    files_reader = types.SimpleNamespace(get=lambda timeout=None: files.get(), empty=files.empty)

    def start():
        args = (1, tmp_path, DELETER_CONFIG, deletion, files_reader, results, shutdown, folders, watch)
        process = ctx.Process(target=deleter.deleter_process, args=args)
        process.start()
        return process

    # More folders than a pipe holds by default.
    offered = [cold_file(f"{i:04d}_g0", "a.bin") for i in range(1500)]
    worker = replacement = start()
    try:
        for path in [*offered, cold_file("stuck", "stuck.bin")]:
            files.put(path)
        deadline = time.monotonic() + 30
        while not watch.path().endswith("stuck.bin") or watch.stalled_for(time.monotonic()) == 0:
            assert time.monotonic() < deadline, "the deleter never reached the stuck file"
            time.sleep(0.01)

        guard = StallGuard("Deleter", watch, 1.0, logging.getLogger("test"))
        replacement = guard.check(worker, start, now=time.monotonic() + 2)
        folder_paths = {os.path.dirname(path) for path in offered}
        with pytest.raises(queue.Empty):  # the folder cleaner reads again
            while True:
                assert folders.get(timeout=0) in folder_paths
        files.put(cold_file("after", "a.bin"))
        assert folders.get(timeout=30) == str(tmp_path / "after")
    finally:
        for process in (worker, replacement):
            process.kill()
            process.join(10)


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs fork")
def test_call_that_returns_just_before_the_kill_leaves_no_lock(tmp_path, monkeypatch):
    """The stuck unlink returns between the check and the kill, and the deleter goes on to its queue."""
    ctx = multiprocessing.get_context("fork")
    deletion, shutdown, returns = ctx.Event(), ctx.Event(), ctx.Event()
    deletion.set()
    files, results, watch = ctx.Queue(), PipeQueue(), OpWatch(ctx)
    real_unlink = os.unlink

    def unlink(path):
        if path.endswith("stuck.bin"):
            returns.wait()
        real_unlink(path)

    monkeypatch.setattr(deleter.os, "unlink", unlink)

    def offer_cold_file(name):
        path = tmp_path / name
        path.write_bytes(b"x")
        os.utime(path, (1, 1))
        crawler = ctx.Process(target=files.put, args=(str(path),))
        crawler.start()
        crawler.join(10)
        return path

    def start():
        args = (1, tmp_path, DELETER_CONFIG, deletion, files, results, shutdown, None, watch)
        process = ctx.Process(target=deleter.deleter_process, args=args)
        process.start()
        return process

    worker = replacement = start()
    kill = worker.kill

    def late_kill():
        returns.set()
        time.sleep(0.5)  # unless it is held, the deleter now waits for a file, with the queue's read lock
        kill()

    monkeypatch.setattr(worker, "kill", late_kill)
    try:
        offer_cold_file("stuck.bin")
        deadline = time.monotonic() + 30
        while watch.stalled_for(time.monotonic()) < 0.2:
            assert time.monotonic() < deadline, "the deleter never got stuck"
            time.sleep(0.01)

        guard = StallGuard("Deleter", watch, 0.1, logging.getLogger("test"))
        replacement = guard.check(worker, start)
        assert worker.exitcode == -signal.SIGKILL
        after = offer_cold_file("after.bin")
        deadline = time.monotonic() + 10
        while after.exists():
            assert time.monotonic() < deadline, "the replacement never got a file"
            time.sleep(0.01)
    finally:
        kill()
        replacement.kill()
        for process in (worker, replacement):
            process.join(10)
