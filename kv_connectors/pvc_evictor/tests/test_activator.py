"""Unit tests for activator process configuration handling."""

import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processes.activator import activator_process  # noqa: E402


def test_activator_uses_config_log_level():
    """Activator must honour config_dict["log_level"], not hardcode 'INFO'."""
    with (
        patch("processes.activator.setup_logging") as mock_setup_logging,
        patch("processes.activator.get_disk_usage_from_statvfs"),
    ):
        shutdown_event = multiprocessing.Event()
        shutdown_event.set()  # exit loop immediately

        config_dict = {"log_level": "DEBUG", "log_file_path": None}
        activator_process(
            process_num=9,
            mount_path="/tmp",
            cleanup_threshold=85.0,
            target_threshold=70.0,
            logger_interval=0.5,
            deletion_event=multiprocessing.Event(),
            result_queue=multiprocessing.Queue(),
            shutdown_event=shutdown_event,
            config_dict=config_dict,
        )

        mock_setup_logging.assert_called_once_with("DEBUG", 9, None)


def test_activator_uses_config_log_file_path():
    """Activator must pass log_file_path from config_dict to setup_logging."""
    with (
        patch("processes.activator.setup_logging") as mock_setup_logging,
        patch("processes.activator.get_disk_usage_from_statvfs"),
    ):
        shutdown_event = multiprocessing.Event()
        shutdown_event.set()

        config_dict = {"log_level": "WARNING", "log_file_path": "/tmp/evictor.log"}
        activator_process(
            process_num=9,
            mount_path="/tmp",
            cleanup_threshold=85.0,
            target_threshold=70.0,
            logger_interval=0.5,
            deletion_event=multiprocessing.Event(),
            result_queue=multiprocessing.Queue(),
            shutdown_event=shutdown_event,
            config_dict=config_dict,
        )

        mock_setup_logging.assert_called_once_with("WARNING", 9, "/tmp/evictor.log")


def _run_replacement_activator(monkeypatch, usage_percent, deletion_was_on):
    """Run one poll of an activator that starts with the shared deletion flag already set or clear.

    Returns the deletion flag observed after that poll (before shutdown clears it)
    and the result queue holding the stats the activator reported.
    """
    from processes import activator

    monkeypatch.setattr(activator, "setup_logging", lambda *args: None)
    usage = SimpleNamespace(usage_percent=usage_percent, used_bytes=1, available_bytes=1, total_bytes=2)
    monkeypatch.setattr(activator, "get_disk_usage_from_statvfs", lambda path: usage)

    deletion_event = multiprocessing.Event()
    if deletion_was_on:
        deletion_event.set()
    shutdown_event = multiprocessing.Event()
    result_queue = multiprocessing.Queue()
    observed = []

    def stop_after_poll(interval):
        observed.append(deletion_event.is_set())
        shutdown_event.set()

    monkeypatch.setattr(activator.time, "sleep", stop_after_poll)
    activator.activator_process(9, "/cache", 85.0, 70.0, 0.5, deletion_event, result_queue, shutdown_event, {})
    return observed, result_queue


def test_replacement_activator_turns_deletion_off_below_target(monkeypatch):
    """Deletion left on by a dead activator must stop once usage is back under the target."""
    observed, _ = _run_replacement_activator(monkeypatch, usage_percent=60.0, deletion_was_on=True)

    assert observed == [False], "replacement activator left deletion on with usage below the target"


def test_replacement_activator_keeps_deletion_on_above_target(monkeypatch, caplog):
    """Deletion left on stays on between the target and cleanup thresholds, without activating again."""
    import logging

    caplog.set_level(logging.INFO)
    observed, result_queue = _run_replacement_activator(monkeypatch, usage_percent=80.0, deletion_was_on=True)

    assert observed == [True]
    assert not any(record.message.startswith("DELETION_START:") for record in caplog.records)
    stats_type, _, stats = result_queue.get(timeout=5)
    assert stats_type == "activator_stats"
    assert stats["deletion_active"] is True


def test_replacement_activator_keeps_deletion_on_above_cleanup_threshold(monkeypatch, caplog):
    """Deletion left on stays on above the cleanup threshold, without a second activation."""
    import logging

    caplog.set_level(logging.INFO)
    observed, _ = _run_replacement_activator(monkeypatch, usage_percent=90.0, deletion_was_on=True)

    assert observed == [True]
    assert not any(record.message.startswith("DELETION_START:") for record in caplog.records)


def test_activator_starting_with_deletion_off_turns_it_on_above_cleanup_threshold(monkeypatch):
    """Reading the shared flag on startup must not stop a fresh activation."""
    observed, _ = _run_replacement_activator(monkeypatch, usage_percent=90.0, deletion_was_on=False)

    assert observed == [True]
