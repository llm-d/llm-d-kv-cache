"""Stall detection for a worker's filesystem calls.

A call such as ``unlink`` on an unhealthy PVC can block in the kernel without
returning or raising, which leaves the worker alive but making no progress.
"""

import logging
import multiprocessing
import time
from collections.abc import Callable
from typing import Any

PATH_BYTES = 1024


class OpWatch:
    """The start time and path of a worker's current filesystem call, in shared memory.

    The worker calls ``begin`` before the call and ``end`` after it, and
    ``advance`` when it got work done. The main process reads how long the call
    has run. Reads are not synchronized with writes; a torn read only affects a
    log line. Before it kills the worker, the main process calls ``hold``. If the
    call returns after that, the worker waits in ``end``, so it cannot die while
    it holds the lock of a shared queue or event.
    """

    def __init__(self, ctx: Any = multiprocessing):
        self._started = ctx.RawValue("d", 0.0)
        self._path = ctx.RawArray("c", PATH_BYTES)
        self._progress = ctx.RawValue("Q", 0)
        self._gate = ctx.Semaphore(1)

    def begin(self, path: str) -> None:
        self._path.value = path.encode(errors="replace")[: PATH_BYTES - 1]
        self._started.value = time.monotonic()

    def end(self) -> None:
        self._started.value = 0.0
        with self._gate:  # never opens again for a worker on hold
            pass

    def advance(self) -> None:
        """Records real progress, such as a deleted file. A call that returned is none."""
        self._progress.value += 1

    def hold(self, timeout: float, now: float) -> bool:
        """Keeps the worker from leaving its call until ``clear``. False when the call has returned meanwhile."""
        if not self._gate.acquire(timeout=1.0):
            return False  # the worker is in end()
        if self.stalled_for(now) >= timeout:
            return True
        self._gate.release()
        return False

    def clear(self) -> None:
        """Resets the watch for the next worker. The previous one must have exited."""
        self._started.value = 0.0
        self._gate.acquire(block=False)  # closed by hold, or by a worker that died in end()
        self._gate.release()

    def stalled_for(self, now: float) -> float:
        """Seconds the current call has run, or 0 when no call is in progress."""
        started = self._started.value
        return now - started if started else 0.0

    def path(self) -> str:
        return self._path.value.decode(errors="replace")

    def progress(self) -> int:
        """How often a worker advanced, across every worker that used this watch."""
        return self._progress.value


def watched(watch: OpWatch | None, path: str, call: Callable[[str], Any]) -> Any:
    """Runs call(path), recorded on watch when there is one."""
    if watch is None:
        return call(path)
    watch.begin(path)
    try:
        return call(path)
    finally:
        watch.end()


class StallGuard:
    """Replaces a worker whose filesystem call runs longer than timeout, once until it makes progress.

    On a stall the worker is killed and replaced only after it has exited.
    It gets SIGKILL, not SIGTERM: a forked worker inherits the evictor's
    SIGTERM handler, which would shut the whole evictor down. If the worker
    cannot be stopped, or its replacement stalls before it makes progress, the
    guard reports it unhealthy and only keeps watching, so a broken mount does
    not cause a restart loop. Progress ends both and allows the next restart.
    """

    def __init__(self, name: str, watch: OpWatch, timeout: float, logger: logging.Logger, join_timeout: float = 5.0):
        self.name = name
        self.watch = watch
        self.timeout = timeout
        self.logger = logger
        self.join_timeout = join_timeout
        self.unhealthy = False
        self._restarted_at: int | None = None  # the watch's progress at the last restart

    def check(self, process: Any, start_replacement: Callable[[], Any], now: float | None = None) -> Any:
        """Returns the worker process to keep: process, or a replacement started by start_replacement."""
        if self.timeout <= 0:
            return process
        progress = self.watch.progress()
        if self._restarted_at is not None and progress > self._restarted_at:
            self._restarted_at = None
            if self.unhealthy:
                self.logger.info("%s recovered: it makes progress again", self.name)
                self.unhealthy = False
        now = time.monotonic() if now is None else now
        stalled_for = self.watch.stalled_for(now)
        if stalled_for < self.timeout or self.unhealthy:
            return process
        path = self.watch.path()
        if self._restarted_at is not None:
            self.logger.error(
                "%s is unhealthy: its replacement stalled for %.0fs on %s without progress; not replacing it again",
                self.name,
                stalled_for,
                path,
            )
            self.unhealthy = True
            return process
        if not self.watch.hold(self.timeout, now):
            return process  # the call has returned meanwhile
        self.logger.error("%s stalled for %.0fs on %s; replacing it", self.name, stalled_for, path)
        # Counted before the kill: if the worker exits only after the join, the
        # main loop finds it dead and starts the replacement itself.
        self._restarted_at = progress
        process.kill()
        process.join(self.join_timeout)
        if process.is_alive():
            self.logger.error(
                "%s is unhealthy: it did not exit after SIGKILL (blocked in the kernel); not replacing it", self.name
            )
            self.unhealthy = True
            return process
        self.watch.clear()
        return start_replacement()
