"""A queue between processes that a killed writer cannot break."""

import contextlib
import copy
import fcntl
import io
import multiprocessing
import os
import pickle
import queue
import select
import time
from collections import deque
from typing import Any

PIPE_BYTES = 1024 * 1024  # the most an unprivileged process may ask for on Linux
FULL_POLL_SECONDS = 0.01  # how often a writer looks again whether a full BoundedPipeQueue has room


class PipeQueue:
    """A bounded queue over one pipe, with any number of writers and one reader.

    multiprocessing.Queue writes from a background thread, under a lock that all
    its writers share. SIGKILL during such a write leaves the lock taken, and no
    process can write again. Here put() is one non-blocking write of at most
    PIPE_BUF bytes, which the kernel does completely or not at all. With no lock
    and no thread, a writer can be killed at any time.
    """

    def __init__(self) -> None:
        self._reader, self._writer = multiprocessing.Pipe(duplex=False)
        os.set_blocking(self._writer.fileno(), False)
        with contextlib.suppress(AttributeError, OSError):  # Linux only
            fcntl.fcntl(self._writer.fileno(), fcntl.F_SETPIPE_SZ, PIPE_BYTES)
        self._items: deque[Any] = deque()

    def put(self, item: Any, timeout: float = 0.0) -> None:
        """Adds item, or raises queue.Full when there is no room within timeout seconds."""
        data = pickle.dumps(item)
        if len(data) > select.PIPE_BUF:
            raise ValueError(f"{len(data)} bytes do not fit into one write of {select.PIPE_BUF}")
        deadline = time.monotonic() + timeout
        while True:
            try:
                os.write(self._writer.fileno(), data)
                return
            except BlockingIOError:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([], [self._writer], [], left)[1]:
                    raise queue.Full from None

    def put_nowait(self, item: Any) -> None:
        self.put(item)

    def get(self, timeout: float | None = None) -> Any:
        """Returns the next item, or raises queue.Empty when none arrives within timeout seconds."""
        if not self._items:
            if not self._reader.poll(timeout):
                raise queue.Empty
            self._read_pipe()
        return self._items.popleft()

    def empty(self) -> bool:
        """For the reader: whether get() would have to wait."""
        return not self._items and not self._reader.poll()

    def _read_pipe(self) -> None:
        """Takes everything out of the pipe. The buffer holds a full pipe, so no item is cut."""
        unread = io.BytesIO(os.read(self._reader.fileno(), PIPE_BYTES))
        while unread.tell() < unread.getbuffer().nbytes:
            self._items.append(pickle.load(unread))


class BoundedPipeQueue(PipeQueue):
    """A PipeQueue for at most maxsize items, which knows how many it holds.

    Every writer counts what it puts in a slot of its own, and the reader counts
    what it handed out. No number has two writers, so none needs a lock. After a
    process was killed the total can be too high: a writer may have counted an
    item that it never wrote, and a reader takes with it the items it had read
    from the pipe. The next read corrects both, because it empties the pipe:
    whatever the reader does not hold then is gone.
    """

    def __init__(self, maxsize: int, writers: int) -> None:
        super().__init__()
        self._maxsize = maxsize
        self._put_counts = multiprocessing.RawArray("q", writers)
        self._got_count = multiprocessing.RawValue("q", 0)
        self._slot = 0

    def writer(self, slot: int) -> "BoundedPipeQueue":
        """This queue for the writer that counts in slot. Only one live process may use a slot."""
        handle = copy.copy(self)
        handle._slot = slot
        return handle

    def qsize(self) -> int:
        """How many items were put and not yet returned by get(). Approximate while others put or get."""
        return max(0, sum(self._put_counts) - self._got_count.value)

    def put(self, item: Any, timeout: float = 0.0) -> None:
        """Adds item, or raises queue.Full. Writers that race for the last place can exceed maxsize by one each."""
        deadline = time.monotonic() + timeout
        while self.qsize() >= self._maxsize:
            left = deadline - time.monotonic()
            if left <= 0:
                raise queue.Full
            time.sleep(min(left, FULL_POLL_SECONDS))
        # Counted first: the reader may already have the item when the write returns.
        self._put_counts[self._slot] += 1
        try:
            super().put(item, max(0.0, deadline - time.monotonic()))
        except Exception:
            self._put_counts[self._slot] -= 1
            raise

    def get(self, timeout: float | None = None) -> Any:
        if not self._items:
            self._reader.poll(timeout)
            put = sum(self._put_counts)  # read first: these items are in the pipe or gone
            if self._reader.poll():
                self._read_pipe()
            self._got_count.value = put - len(self._items)
            if not self._items:
                raise queue.Empty
        self._got_count.value += 1
        return self._items.popleft()
