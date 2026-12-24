"""A queue between processes that a killed writer cannot break."""

import contextlib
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
            # The buffer holds a full pipe, so a read never ends inside an item.
            unread = io.BytesIO(os.read(self._reader.fileno(), PIPE_BYTES))
            while unread.tell() < unread.getbuffer().nbytes:
                self._items.append(pickle.load(unread))
        return self._items.popleft()
