"""Tests for the crawler rescan backoff."""

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processes.crawler import (  # noqa: E402
    RESCAN_DELAY_DELETING_MAX_SECONDS,
    RESCAN_DELAY_MAX_SECONDS,
    RESCAN_DELAY_MIN_SECONDS,
    next_rescan_delay,
    wait_before_rescan,
)


def test_backoff_doubles_while_nothing_is_queued_and_caps():
    delay = RESCAN_DELAY_MIN_SECONDS
    seen = []
    for _ in range(8):
        delay = next_rescan_delay(delay, queued_this_sweep=0)
        seen.append(delay)
    assert seen[:3] == [2.0, 4.0, 8.0]
    assert seen[-1] == RESCAN_DELAY_MAX_SECONDS


def test_backoff_resets_after_a_sweep_queues_files():
    assert next_rescan_delay(RESCAN_DELAY_MAX_SECONDS, queued_this_sweep=5) == RESCAN_DELAY_MIN_SECONDS


def test_wait_wakes_when_deletion_turns_on():
    deletion, shutdown = threading.Event(), threading.Event()
    threading.Timer(0.2, deletion.set).start()
    start = time.monotonic()
    wait_before_rescan(30.0, deletion, shutdown)
    assert time.monotonic() - start < 2.0


def test_backoff_caps_lower_while_deleting():
    assert next_rescan_delay(RESCAN_DELAY_MAX_SECONDS, 0, deleting=True) == RESCAN_DELAY_DELETING_MAX_SECONDS


def test_wait_wakes_when_deletion_turns_off_then_on_again():
    deletion, shutdown = threading.Event(), threading.Event()
    deletion.set()
    threading.Timer(0.2, deletion.clear).start()
    threading.Timer(1.2, deletion.set).start()
    start = time.monotonic()
    wait_before_rescan(30.0, deletion, shutdown)
    assert time.monotonic() - start < 3.0


def test_wait_wakes_on_shutdown():
    deletion, shutdown = threading.Event(), threading.Event()
    threading.Timer(0.2, shutdown.set).start()
    start = time.monotonic()
    wait_before_rescan(30.0, deletion, shutdown)
    assert time.monotonic() - start < 2.0


def test_crawler_lists_only_buckets_of_its_shard(tmp_path, monkeypatch):
    import processes.crawler as crawler

    cache = tmp_path / "cache"
    for bucket in ("ab0", "ab1", "ab2"):  # 0xab0 % 16 == 0, then 1, 2
        leaf = cache / "model_abc123def456_r0" / bucket / "de_g0"
        leaf.mkdir(parents=True)
        (leaf / f"{bucket}.bin").write_bytes(b"x")

    listed = []
    real_is_dir_empty = crawler.is_dir_empty

    def recording_is_dir_empty(path):
        listed.append(Path(path).name)
        return real_is_dir_empty(path)

    monkeypatch.setattr(crawler, "is_dir_empty", recording_is_dir_empty)
    files = list(crawler.stream_cache_files_with_mapper(cache, (0, 0), hex_bucket_len=3))

    assert [f.name for f in files] == ["ab0.bin"]
    assert "ab1" not in listed and "ab2" not in listed


def test_crawler_rescans_when_deletion_turns_on_before_the_backoff_wait(tmp_path, monkeypatch):
    """Deletion turning on after the backoff is chosen must not leave the crawler idle."""
    import queue

    import processes.crawler as crawler

    deletion, shutdown = threading.Event(), threading.Event()
    sweeps = []

    def walk(*args, **kwargs):
        sweeps.append(time.monotonic())
        return iter(())

    real_next_rescan_delay = crawler.next_rescan_delay

    def activate_after_delay_choice(previous_delay, queued_this_sweep, deleting=False):
        # The sweep queued nothing while deletion was off, so the idle backoff applies.
        real_next_rescan_delay(previous_delay, queued_this_sweep, deleting)
        delay = 30.0  # a long idle backoff, so a missed wake-up is unambiguous
        # The activator crosses the cleanup threshold before the crawler waits.
        deletion.set()
        return delay

    monkeypatch.setattr(crawler, "stream_cache_files_with_mapper", walk)
    monkeypatch.setattr(crawler, "setup_logging", lambda *args: None)
    monkeypatch.setattr(crawler, "next_rescan_delay", activate_after_delay_choice)

    thread = threading.Thread(
        target=crawler.crawler_process,
        args=(
            0,
            (0, 15),
            tmp_path,
            {
                "file_queue_min_size": 1,
                "file_queue_maxsize": 2,
                "file_access_time_threshold_minutes": 60,
            },
            deletion,
            queue.Queue(),
            queue.Queue(),
            shutdown,
        ),
    )
    thread.start()
    try:
        deadline = time.monotonic() + 3.0
        while len(sweeps) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(sweeps) >= 2, "crawler stayed in the idle backoff after deletion turned on"
    finally:
        shutdown.set()
        thread.join(2)
    assert not thread.is_alive()
