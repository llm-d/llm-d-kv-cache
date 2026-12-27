"""Tests for the queue that a killed writer cannot break."""

import multiprocessing
import os
import queue
import select
import signal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.pipe_queue import BoundedPipeQueue, PipeQueue  # noqa: E402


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


def test_bounded_queue_counts_items_until_they_are_handed_out():
    items = BoundedPipeQueue(maxsize=3, writers=2)
    first, second = items.writer(0), items.writer(1)
    first.put("/kv/a")
    second.put("/kv/b")
    first.put("/kv/c")
    with pytest.raises(queue.Full):
        second.put("/kv/d", timeout=0.02)

    # The reader has taken all three out of the pipe now, but two of them still wait.
    assert items.get(timeout=1) == "/kv/a"
    assert items.qsize() == 2 and not items.empty()
    second.put("/kv/d")
    with pytest.raises(queue.Full):
        first.put("/kv/e")

    assert [items.get(timeout=1) for _ in range(3)] == ["/kv/b", "/kv/c", "/kv/d"]
    assert items.qsize() == 0 and items.empty()


def _run_until_killed(target, items):
    process = multiprocessing.Process(target=target, args=(items,))
    process.start()
    process.join(30)
    assert process.exitcode == -signal.SIGKILL


def _count_and_die_before_the_write(items):
    os.write = lambda *_: os.kill(os.getpid(), signal.SIGKILL)
    items.put("/kv/never-written")


def test_count_is_right_again_after_a_writer_was_killed():
    items = BoundedPipeQueue(maxsize=1, writers=1)
    _run_until_killed(_count_and_die_before_the_write, items)
    with pytest.raises(queue.Full):  # the item it never wrote still counts
        items.put("/kv/next")

    with pytest.raises(queue.Empty):
        items.get(timeout=0)
    items.put("/kv/next")  # its replacement uses the same slot
    assert items.qsize() == 1
    assert items.get(timeout=1) == "/kv/next"
    assert items.qsize() == 0


def test_item_is_counted_before_the_reader_can_have_it(monkeypatch):
    items = BoundedPipeQueue(maxsize=10, writers=1)
    write, received = os.write, []

    def write_with_a_waiting_reader(fd, data):
        write(fd, data)
        received.append(items.get(timeout=0))

    monkeypatch.setattr(os, "write", write_with_a_waiting_reader)
    items.put("/kv/a")
    assert received == ["/kv/a"]
    assert items.qsize() == 0


def test_item_that_does_not_fit_is_not_counted():
    items = BoundedPipeQueue(maxsize=1_000_000, writers=1)
    accepted = 0
    with pytest.raises(queue.Full):
        while True:
            items.put("/kv/" + "x" * 100)
            accepted += 1
    assert items.qsize() == accepted
    with pytest.raises(ValueError):
        items.put("x" * select.PIPE_BUF)
    assert items.qsize() == accepted


def _empty_the_pipe_and_die(items):
    read_pipe = items._read_pipe

    def read_and_die():
        read_pipe()
        os.kill(os.getpid(), signal.SIGKILL)

    items._read_pipe = read_and_die
    items.get(timeout=30)


def test_items_lost_with_a_killed_reader_do_not_block_the_writers():
    items = BoundedPipeQueue(maxsize=3, writers=1)
    for i in range(3):
        items.put(i)
    _run_until_killed(_empty_the_pipe_and_die, items)
    with pytest.raises(queue.Full):  # the lost items still count, and nothing is left to read
        items.put("/kv/new")

    with pytest.raises(queue.Empty):  # the replacement looks for the first time
        items.get(timeout=0)
    items.put("/kv/new")
    assert items.get(timeout=1) == "/kv/new"
    assert items.qsize() == 0
