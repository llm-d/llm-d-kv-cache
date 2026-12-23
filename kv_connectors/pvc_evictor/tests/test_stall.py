"""Tests for deleter stall detection."""

import logging
import multiprocessing
import signal
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

    # The replacement works, so a later stall gets its own restart.
    watched(watch, "/kv/b.bin", lambda _: None)
    assert guard.check(replacement, start) is replacement
    watch.begin("/kv/c.bin")
    assert guard.check(replacement, start, now=stalled_now(watch)) is start.started[1]


def test_persistent_stall_reports_unhealthy_without_respawn(caplog):
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(), Starter()
    watch.begin("/kv/a.bin")
    replacement = guard.check(process, start, now=stalled_now(watch))

    # The replacement stalls before finishing any call.
    watch.begin("/kv/b.bin")
    for _ in range(3):
        assert guard.check(replacement, start, now=stalled_now(watch)) is replacement
    assert guard.unhealthy
    assert len(start.started) == 1
    assert replacement.signals == []
    assert "replacement stalled" in caplog.text and "/kv/b.bin" in caplog.text

    # Monitoring continues: the call returning is logged as a recovery.
    with caplog.at_level(logging.INFO):
        watch.end()
        assert guard.check(replacement, start) is replacement
    assert not guard.unhealthy
    assert "recovered" in caplog.text


def test_unkillable_worker_is_not_replaced():
    watch = OpWatch()
    guard = new_guard(watch)
    process, start = FakeProcess(unkillable=True), Starter()
    watch.begin("/kv/a.bin")

    for _ in range(3):
        assert guard.check(process, start, now=stalled_now(watch)) is process

    assert process.signals == ["KILL"]
    assert start.started == []
    assert guard.unhealthy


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
    assert watch.done() == 1
    assert not guard.unhealthy
