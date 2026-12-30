"""Crawler process for discovering and queuing cache files."""

import contextlib
import logging
import multiprocessing
import os
import queue
import re
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from utils.file_age import is_recently_accessed
from utils.logging_helpers import AGGREGATED_LOGGING_INTERVAL_SECONDS, send_stats_to_queue
from utils.pipe_queue import BoundedPipeQueue
from utils.stall import OpWatch, watched
from utils.system import setup_logging

# Module-level logger for functions
logger = logging.getLogger(__name__)

# Constants for hex modulo load balancing
HEX_MODULO_BASE = 16  # Number of possible hex modulo values (0-15)

# Constants for timing and intervals
MINUTES_TO_SECONDS = 60.0  # Conversion factor from minutes to seconds
QUEUE_FULL_SLEEP_SECONDS = 0.1  # Sleep duration when queue is full
DISCOVERY_LOG_INTERVAL = 10000  # Log every N files discovered
QUEUE_PUT_TIMEOUT_SECONDS = 0.1  # Timeout for non-blocking queue put
RESCAN_DELAY_MIN_SECONDS = 1.0  # Wait between sweeps that queued files
RESCAN_DELAY_MAX_SECONDS = 60.0  # Cap for the backoff after sweeps that queued nothing
RESCAN_DELAY_DELETING_MAX_SECONDS = 5.0  # Lower cap while deletion is on: hot files cool down

# Compiled patterns for strict hex validation and width-independent rank discovery
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_RANK_DIR_RE = re.compile(r"^.+_r[0-9]+$")
_LEGACY_RANK_DIR_RE = re.compile(r"^rank_[0-9]+$")


def next_rescan_delay(previous_delay: float, queued_this_sweep: int, deleting: bool = False) -> float:
    """Back off between sweeps that queue nothing (e.g. every file is still hot)."""
    if queued_this_sweep > 0:
        return RESCAN_DELAY_MIN_SECONDS
    cap = RESCAN_DELAY_DELETING_MAX_SECONDS if deleting else RESCAN_DELAY_MAX_SECONDS
    return min(previous_delay * 2, cap)


def wait_before_rescan(delay: float, deletion_event, shutdown_event, was_deleting: bool | None = None) -> None:
    """Sleep up to `delay`, waking early on shutdown or when deletion turns on.

    `was_deleting` is the deletion state the caller saw when it chose `delay`.
    Passing it catches deletion turning on between that check and this wait,
    which would otherwise go unnoticed and leave the crawler sleeping for the
    whole idle backoff (up to RESCAN_DELAY_MAX_SECONDS).
    """
    if was_deleting is None:
        was_deleting = deletion_event.is_set()
    deadline = time.monotonic() + delay
    while not shutdown_event.is_set():
        remaining = deadline - time.monotonic()
        deleting = deletion_event.is_set()
        if remaining <= 0 or (deleting and not was_deleting):
            return
        was_deleting = deleting
        shutdown_event.wait(min(remaining, 0.5))


def safe_scandir(path: str, op_watch: OpWatch | None = None) -> Iterator[os.DirEntry]:
    """
    Safely scan a directory, handling filesystem errors.

    Yields directory entries, or nothing when the directory cannot be opened.
    This reduces exception handling duplication while maintaining streaming behavior.
    Opening it and each step to the next entry are recorded on op_watch (if provided).
    Such a step also asks for the type of the entry, which takes a stat on some
    filesystems; the entry keeps the answer for the caller's is_dir().
    """
    try:
        entries = watched(op_watch, path, os.scandir)
    except (OSError, PermissionError):
        return

    def next_entry(_: str) -> os.DirEntry | None:
        entry = next(entries, None)
        if entry is not None:
            with contextlib.suppress(OSError):
                entry.is_dir(follow_symlinks=False)
        return entry

    with entries:
        while (entry := watched(op_watch, path, next_entry)) is not None:
            yield entry


def hex_to_int(hex_str: str) -> int | None:
    """Convert a plain hexadecimal string to integer."""
    if not isinstance(hex_str, str) or not _HEX_RE.fullmatch(hex_str):
        return None
    return int(hex_str, 16)


def get_hex_modulo_ranges(num_processes: int = 8) -> list[tuple[int, int]]:
    """
    Get hex modulo ranges for each crawler process.

    Valid num_processes: Powers of 2 from 1 to HEX_MODULO_BASE (1, 2, 4, 8, 16)
    Divides the 16 possible hex modulo values (0-15) evenly across processes.

    Examples:
    - 1 process:  %16 in [0, 15] (all values)
    - 2 processes: %16 in [0, 7] and [8, 15]
    - 4 processes: %16 in [0, 3], [4, 7], [8, 11], [12, 15]
    - 8 processes: %16 in [0, 1], [2, 3], ..., [14, 15]
    - 16 processes: %16 in [0], [1], ..., [15] (one value each)
    """
    # Generate valid counts: all powers of 2 from 1 to HEX_MODULO_BASE
    import math

    valid_counts = [2**i for i in range(int(math.log2(HEX_MODULO_BASE)) + 1)]
    if num_processes not in valid_counts:
        raise ValueError(f"NUM_CRAWLER_PROCESSES must be a power of 2 from 1 to {HEX_MODULO_BASE}, got {num_processes}")

    ranges = []
    values_per_process = HEX_MODULO_BASE // num_processes

    for i in range(num_processes):
        modulo_range_min = i * values_per_process
        modulo_range_max = modulo_range_min + values_per_process - 1
        ranges.append((modulo_range_min, modulo_range_max))

    return ranges


def _iter_rank_dirs(cache_path: Path, op_watch: OpWatch | None = None) -> Iterator[os.DirEntry]:
    """
    Recursively yield directories that directly contain first-level hex buckets.

    Supports both:
    - New layout: <root>/<safe_model_name>_<sha256>_r<rank>/<hhh>/
    - Old layout: <root>/<model>/.../rank_<rank>/<dtype>/<hhh>/
    """
    # Stack entries are (dir_path, mode):
    # - "prefix": ordinary directory prefix; traverse all non-symlink subdirs.
    # - "rank": already yielded as a candidate rank/dtype dir; skip plain-hex
    #   bucket subdirs so off-shard buckets are never opened, while still
    #   traversing non-hex subdirs (e.g. extra_r1/nested/...).
    # - "legacy_rank": inside rank_<digits>/; immediate subdirs are compatibility
    #   <dtype> rank dirs (including hex names like bf16), while non-hex subdirs
    #   are also traversed as "rank" so rank_0/nested/... is discovered.
    stack: list[tuple[str, str]] = [(str(cache_path), "prefix")]
    while stack:
        current, mode = stack.pop()
        for entry in safe_scandir(current, op_watch):
            # follow_symlinks=False: avoid unbounded recursion if a symlink
            # cycle is present under the cache root.
            if not entry.is_dir(follow_symlinks=False):
                continue

            if mode == "legacy_rank":
                if _LEGACY_RANK_DIR_RE.fullmatch(entry.name):
                    stack.append((entry.path, "legacy_rank"))
                elif _RANK_DIR_RE.fullmatch(entry.name):
                    yield entry
                    stack.append((entry.path, "rank"))
                else:
                    yield entry
                    if not _HEX_RE.fullmatch(entry.name):
                        stack.append((entry.path, "rank"))
                continue

            if mode == "rank" and _HEX_RE.fullmatch(entry.name):
                continue

            if _RANK_DIR_RE.fullmatch(entry.name):
                yield entry
                stack.append((entry.path, "rank"))
            elif _LEGACY_RANK_DIR_RE.fullmatch(entry.name):
                stack.append((entry.path, "legacy_rank"))
            else:
                stack.append((entry.path, "prefix"))


def is_dir_empty(dir_path: str) -> bool:
    """Check if a directory is completely empty."""
    try:
        with os.scandir(dir_path) as entries:
            for _ in entries:
                return False
        return True
    except (OSError, PermissionError):
        return False


def queue_folder(
    folder_path: str,
    folder_queue: Any,
    on_empty_folder_discovered: Any,
    min_age_seconds: float = 0.0,
    op_watch: OpWatch | None = None,
):
    """Offer an empty folder to the background cleaner.

    Skips folders modified within ``min_age_seconds`` to avoid racing a writer
    that just created the directory and is about to populate it. The cleaner
    only rmdir's empty directories, so this age guard is defense-in-depth on
    top of that: it keeps freshly-created, about-to-be-written buckets out of
    the cleanup queue entirely. A folder filtered out here is simply
    re-evaluated on the next crawl sweep.
    """
    if min_age_seconds > 0.0:
        try:
            if time.time() - watched(op_watch, folder_path, os.lstat).st_mtime < min_age_seconds:
                return
        except OSError:
            # Vanished or unreadable - nothing to clean up.
            return
    if on_empty_folder_discovered:
        on_empty_folder_discovered(folder_path)
    if folder_queue is not None:
        with contextlib.suppress(Exception):
            folder_queue.put_nowait(folder_path)


def stream_cache_files_with_mapper(
    cache_path: Path,
    hex_modulo_range: tuple[int, int] | None = None,
    hex_bucket_len: int = 3,
    on_empty_folder_discovered: Any = None,
    folder_queue: Any = None,
    dir_cleanup_ttl_seconds: float = 0.0,
    op_watch: OpWatch | None = None,
) -> Iterator[Path]:
    """
    Stream cache files under the collapsed FileMapper layout introduced in #585.

    On-disk layout:
        <root>/<safe_model_name>_<sha256-12>_r<rank>/<hex_bucket_len-chars>/<hh>_g<group_idx>/*.bin

    The walker recognizes rank directories by the '_r<digits>' suffix, then
    iterates the first-level hex bucket (hex_bucket_len hex chars), filters by
    hex_modulo_range, and yields *.bin files from any second-level bucket
    underneath (typically {hh}_g{group_idx}, but kept agnostic so we don't
    depend on the group-index encoding).

    Empty directories encountered along the way are offered to the folder
    cleaner via folder_queue, subject to the dir_cleanup_ttl_seconds age guard.

    Each filesystem call is recorded on op_watch (if provided) so the main
    process can tell a call that never returns from a paused crawler.

    Yields Path objects.
    """
    if not watched(op_watch, str(cache_path), os.path.exists):
        logger.warning(f"cache_path does not exist: {cache_path}")
        return

    modulo_range_min, modulo_range_max = hex_modulo_range if hex_modulo_range else (0, HEX_MODULO_BASE - 1)

    for rank_dir in _iter_rank_dirs(cache_path, op_watch):
        # If the rank directory itself is empty, queue it!
        if watched(op_watch, rank_dir.path, is_dir_empty):
            queue_folder(rank_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds, op_watch)
            continue

        has_rank_entries = False
        # Iterate first-level hex buckets (hex_bucket_len hex chars).
        for hex3_dir in safe_scandir(rank_dir.path, op_watch):
            has_rank_entries = True
            if not hex3_dir.is_dir(follow_symlinks=False) or len(hex3_dir.name) != hex_bucket_len:
                continue

            # Apply hex modulo filtering before listing the bucket, so each crawler
            # only opens the buckets of its own shard.
            hex_int = hex_to_int(hex3_dir.name)
            if hex_int is None:
                continue
            hex_mod = hex_int % HEX_MODULO_BASE
            if not (modulo_range_min <= hex_mod <= modulo_range_max):
                continue

            # If the hex3 directory itself is empty, queue it!
            if watched(op_watch, hex3_dir.path, is_dir_empty):
                queue_folder(hex3_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds, op_watch)
                continue

            has_hex2_dirs = False
            # Iterate second-level buckets ({hh}_g{group_idx} or similar).
            for hex2_dir in safe_scandir(hex3_dir.path, op_watch):
                if not hex2_dir.is_dir(follow_symlinks=False):
                    continue
                has_hex2_dirs = True

                has_bin_files = False
                for bin_file_entry in safe_scandir(hex2_dir.path, op_watch):
                    if bin_file_entry.is_file(follow_symlinks=False) and bin_file_entry.name.endswith(".bin"):
                        has_bin_files = True
                        yield Path(bin_file_entry.path)

                if not has_bin_files:
                    queue_folder(
                        hex2_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds, op_watch
                    )

            if not has_hex2_dirs:
                queue_folder(hex3_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds, op_watch)

        if not has_rank_entries and watched(op_watch, rank_dir.path, is_dir_empty):
            queue_folder(rank_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds, op_watch)


def admitted_files(
    file_stream, get_queue_size, deletion_event, shutdown_event, min_queue_size, max_queue_size, on_pause=None
):
    """Pause before advancing traversal while the current queue target is full.

    Queue size is approximate: callers retry a bounded put before advancing.
    Recheck pressure on each wake so a full prefill queue can resume immediately
    when deletion activates. Event.wait also makes shutdown interrupt the pause.
    """
    while not shutdown_event.is_set():
        target = max_queue_size if deletion_event.is_set() else min_queue_size
        if get_queue_size() >= target:
            if on_pause is not None:
                on_pause()
            shutdown_event.wait(QUEUE_FULL_SLEEP_SECONDS)
            continue
        try:
            yield next(file_stream)
        except StopIteration:
            return


def crawler_process(
    process_id: int,
    hex_modulo_range: tuple[int, int],
    cache_path: Path,
    config_dict: dict,
    deletion_event: multiprocessing.Event,
    file_queue: BoundedPipeQueue,
    result_queue: multiprocessing.Queue,
    shutdown_event: multiprocessing.Event,
    folder_queue: Any = None,
    op_watch: OpWatch | None = None,
):
    """
    Crawler process (P1-PN): Discovers files and queues them for deletion.

    Uses streaming discovery to avoid memory accumulation. A finished sweep
    counts as progress on op_watch (if provided).
    """
    process_num = process_id + 1  # P1-PN
    log_file = config_dict.get("log_file_path")
    setup_logging(config_dict.get("log_level", "INFO"), process_num, log_file)
    logger = logging.getLogger(f"crawler_{process_num}")

    modulo_range_min, modulo_range_max = hex_modulo_range
    min_queue_size = config_dict["file_queue_min_size"]
    max_queue_size = config_dict["file_queue_maxsize"]
    access_time_threshold_seconds = config_dict["file_access_time_threshold_minutes"] * MINUTES_TO_SECONDS

    # Convert decimal range to hex characters for clarity
    if modulo_range_min == modulo_range_max:
        hex_chars = f"'{format(modulo_range_min, 'x')}'"
    else:
        hex_chars = f"'{format(modulo_range_min, 'x')}'-'{format(modulo_range_max, 'x')}'"

    # Log crawler startup information
    logger.info(
        f"Crawler P{process_num} started - hex %{HEX_MODULO_BASE} "
        f"in [{modulo_range_min}, {modulo_range_max}] (hex: {hex_chars})"
    )
    logger.info(
        f"Crawler P{process_num} queue limits: MINQ={min_queue_size} (when OFF), MAXQ={max_queue_size} (when ON)"
    )
    logger.info(
        f"Crawler P{process_num} hex_modulo_range: "
        f"{hex_modulo_range[0]}-{hex_modulo_range[1]} (hex mod {HEX_MODULO_BASE})"
    )

    logger.info(f"Crawler P{process_num} using FileMapper cache structure")

    files_discovered = 0
    files_queued = 0
    files_skipped = 0
    files_skipped_stat_error = 0
    empty_folders_queued = 0
    stat_error_samples = []  # Store first few stat errors for logging
    max_stat_error_samples = 3
    last_stats_send_time = time.time()

    def get_queue_size() -> int:
        """Get approximate queue size (non-blocking)."""
        try:
            return file_queue.qsize()
        except Exception:
            return 0

    def on_empty_folder(*args, **kwargs):
        # Counts empty dirs this crawler discovered and handed to the folder
        # cleaner; the cleaner performs the actual rmdir.
        nonlocal empty_folders_queued
        empty_folders_queued += 1

    def report_stats():
        nonlocal last_stats_send_time
        if time.time() - last_stats_send_time < AGGREGATED_LOGGING_INTERVAL_SECONDS:
            return
        queue_size = get_queue_size()
        last_stats_send_time = send_stats_to_queue(
            result_queue,
            "crawler_stats",
            process_num,
            {
                "files_discovered": files_discovered,
                "files_queued": files_queued,
                "files_skipped": files_skipped,
                "files_skipped_stat_error": files_skipped_stat_error,
                "empty_folders_queued": empty_folders_queued,
                "queue_size": queue_size,
                "deletion_active": deletion_event.is_set(),
            },
            last_stats_send_time,
            interval=AGGREGATED_LOGGING_INTERVAL_SECONDS,
        )

    rescan_delay = RESCAN_DELAY_MIN_SECONDS
    try:
        while not shutdown_event.is_set():
            queued_before_sweep = files_queued
            # Stream files from assigned hex range using FileMapper
            hex_bucket_len = config_dict.get("hex_bucket_len", 3)
            file_stream = stream_cache_files_with_mapper(
                cache_path,
                hex_modulo_range,
                hex_bucket_len=hex_bucket_len,
                on_empty_folder_discovered=on_empty_folder,
                folder_queue=folder_queue,
                dir_cleanup_ttl_seconds=config_dict.get("dir_cleanup_ttl_seconds", 0.0),
                op_watch=op_watch,
            )

            for file_path in admitted_files(
                file_stream,
                get_queue_size,
                deletion_event,
                shutdown_event,
                min_queue_size,
                max_queue_size,
                report_stats,
            ):
                files_discovered += 1
                current_time = time.time()
                report_stats()

                # Check file access time - skip recently accessed files
                # Note: relatime filesystem may not update atime on every access
                # This can cause false positives (deleting "hot" files)
                try:
                    file_stat = watched(op_watch, str(file_path), os.lstat)
                    if not stat.S_ISREG(file_stat.st_mode):
                        continue
                    if is_recently_accessed(file_stat.st_atime, current_time, access_time_threshold_seconds):
                        # File was accessed recently - skip it
                        files_skipped += 1
                        continue
                except (OSError, AttributeError) as e:
                    # If we can't stat the file (deleted, permission error, etc.), skip it
                    files_skipped_stat_error += 1
                    # Log first few errors with details for diagnostics
                    if len(stat_error_samples) < max_stat_error_samples:
                        stat_error_samples.append(f"{file_path}: {type(e).__name__}: {e}")
                    continue

                # Hold this candidate across queue races rather than discarding
                # it. The queue enforces MAXQ; only idle MINQ needs a soft gate.
                while not shutdown_event.is_set():
                    target_size = max_queue_size if deletion_event.is_set() else min_queue_size
                    if not deletion_event.is_set() and get_queue_size() >= min_queue_size:
                        report_stats()
                        shutdown_event.wait(QUEUE_FULL_SLEEP_SECONDS)
                        continue
                    try:
                        file_queue.put(str(file_path), timeout=QUEUE_PUT_TIMEOUT_SECONDS)
                        files_queued += 1
                        break
                    except queue.Full:
                        report_stats()
                    except ValueError as e:  # the path is too long for the queue
                        logger.warning(f"Skipping {file_path}: {e}")
                        break
                else:
                    break

                # Log progress periodically
                if files_queued % 1000 == 0:
                    queue_size = get_queue_size()
                    deletion_state = "ON" if deletion_event.is_set() else "OFF"
                    logger.debug(
                        f"Queued {files_queued} files "
                        f"(discovered {files_discovered}, "
                        f"queue={queue_size}/{target_size}, "
                        f"deletion={deletion_state})"
                    )

                # Log every N files discovered (even if not queued)
                if files_discovered % DISCOVERY_LOG_INTERVAL == 0 and files_discovered > 0:
                    queue_size = get_queue_size()
                    deletion_state = "ON" if deletion_event.is_set() else "OFF"
                    logger.debug(
                        f"Discovered {files_discovered} files total "
                        f"(queued {files_queued}, queue={queue_size}, deletion={deletion_state})"
                    )

            if op_watch is not None:
                op_watch.advance()

            # If we've scanned everything, wait before rescanning. Back off while
            # sweeps queue nothing, so an idle cache is not re-stat'ed every second.
            # Pre-filling the queue while deletion is off is not urgent: deletion turning
            # on wakes the wait below, so only queued work during deletion resets it.
            deleting = deletion_event.is_set()
            queued = files_queued - queued_before_sweep if deleting else 0
            rescan_delay = next_rescan_delay(rescan_delay, queued, deleting)
            wait_before_rescan(rescan_delay, deletion_event, shutdown_event, deleting)

            report_stats()

    except Exception as e:
        logger.exception(f"Crawler P{process_num} error: {e}")
    finally:
        logger.info(
            f"Crawler P{process_num} stopping - discovered {files_discovered}, "
            f"queued {files_queued}, skipped {files_skipped} (access_time), "
            f"skipped_stat_error {files_skipped_stat_error}, "
            f"queued {empty_folders_queued} empty folders for cleanup"
        )
