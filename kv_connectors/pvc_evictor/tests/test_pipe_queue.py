"""Tests for the queue that a killed writer cannot break."""

import multiprocessing
import queue
import select
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.pipe_queue import PipeQueue  # noqa: E402


def test_items_arrive_in_order():
    items = PipeQueue()
    items.put("/kv/a")
    items.put_nowait(("progress", 3, 1024))

    assert items.get(timeout=1) == "/kv/a"
    assert items.get(timeout=1) == ("progress", 3, 1024)
    with pytest.raises(queue.Empty):
        items.get(timeout=0)


def test_full_queue_refuses_items_until_it_is_read():
    items = PipeQueue()
    accepted = 0
    with pytest.raises(queue.Full):
        while True:
            items.put_nowait(accepted)
            accepted += 1
    with pytest.raises(queue.Full):
        items.put(accepted, timeout=0.01)

    assert [items.get(timeout=1) for _ in range(accepted)] == list(range(accepted))
    items.put_nowait("more")
    assert items.get(timeout=1) == "more"


def test_item_larger_than_one_write_is_refused():
    with pytest.raises(ValueError):
        PipeQueue().put("x" * select.PIPE_BUF)


def _put_until_killed(items, full):
    while True:
        try:
            items.put_nowait("/kv/" + "x" * 100)
        except queue.Full:
            full.set()


def _put_one(items):
    items.put("/kv/after", timeout=10)


def test_killed_writer_leaves_the_queue_usable():
    items, full = PipeQueue(), multiprocessing.Event()
    writer = multiprocessing.Process(target=_put_until_killed, args=(items, full))
    writer.start()
    try:
        assert full.wait(30)
    finally:
        writer.kill()
        writer.join(10)

    with pytest.raises(queue.Empty):
        while True:
            assert items.get(timeout=0) == "/kv/" + "x" * 100
    replacement = multiprocessing.Process(target=_put_one, args=(items,))
    replacement.start()
    assert items.get(timeout=30) == "/kv/after"
    replacement.join(10)
    assert replacement.exitcode == 0
