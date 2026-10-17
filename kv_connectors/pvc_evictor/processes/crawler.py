"""Crawler process for discovering and queuing cache files."""

import contextlib
import logging
import multiprocessing
import multiprocessing.queues
import os
import queue
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from utils.file_age import is_recently_accessed
from utils.logging_helpers import AGGREGATED_LOGGING_INTERVAL_SECONDS, send_stats_to_queue
from utils.system import setup_logging
from utils.tmp_files import (
    is_block_tmp_file,
    is_probe_tmp_file,
    is_stale_tmp_file,
)

from processes.deleter import delete_batch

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
# Upper bound on temp-file candidates held in memory during a crawl. Reaching it
# triggers a sweep, so discovery never accumulates an unbounded path list.
TMP_CANDIDATE_CHUNK_SIZE = 256
# How often the crawler that owns probe temp files rescans the cache root for
# them while traversal is paused. They are a handful of files directly under the
# root, so this is cheap, but not cheap enough to repeat on every pause tick.
TMP_PROBE_SWEEP_INTERVAL_SECONDS = 60.0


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


def safe_scandir(path: str) -> Iterator[os.DirEntry]:
    """
    Safely scan a directory, handling filesystem errors.

    Returns an iterator of directory entries, or empty iterator on error.
    This reduces exception handling duplication while maintaining streaming behavior.
    """
    try:
        return os.scandir(path)
    except (OSError, PermissionError):
        return iter([])


def hex_to_int(hex_str: str) -> int | None:
    """Convert hex string to integer."""
    try:
        return int(hex_str, 16)
    except (ValueError, TypeError):
        return None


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


def _iter_rank_dirs(cache_path: Path) -> Iterator[os.DirEntry]:
    """
    Recursively yield directories that directly contain first-level hex buckets.

    Supports both:
    - New layout: <root>/<safe_model_name>_<sha256>_r<rank>/<hhh>/
    - Old layout: <root>/<model>/.../rank_<rank>/<dtype>/<hhh>/
    """
    stack: list[str] = [str(cache_path)]
    while stack:
        current = stack.pop()
        for entry in safe_scandir(current):
            # follow_symlinks=False: avoid unbounded recursion if a symlink
            # cycle is present under the cache root.
            if not entry.is_dir(follow_symlinks=False):
                continue

            # Detect if this directory directly contains valid first-level hex buckets.
            # We check if any of its subdirectories are valid hex buckets (e.g., len 2, 3, or 4).
            is_hex_parent = False
            for sub_entry in safe_scandir(entry.path):
                if sub_entry.is_dir() and len(sub_entry.name) in (2, 3, 4) and hex_to_int(sub_entry.name) is not None:
                    is_hex_parent = True
                    break

            if is_hex_parent:
                yield entry
            else:
                stack.append(entry.path)


def iter_probe_tmp_files(cache_path: Path) -> Iterator[str]:
    """Yield O_DIRECT probe temp files left under the cache root.

    vLLM's ``probe_o_direct`` writes ``.o_direct_probe_<random>.tmp`` beside the
    model's ``config.json``, i.e. in the per-model base directory that sits
    alongside the ``_r<rank>`` directories rather than inside a hex bucket. Both
    the root and its immediate children are scanned, so the file is found
    whichever of the two the deployment uses.

    These files are outside the hex-bucket space the crawlers shard on, so only
    one crawler should call this (see ``owns_probe_cleanup``) to avoid several
    processes racing on the same path.
    """
    for entry in safe_scandir(str(cache_path)):
        if entry.is_file(follow_symlinks=False):
            if is_probe_tmp_file(entry.name):
                yield entry.path
        elif entry.is_dir(follow_symlinks=False):
            for sub_entry in safe_scandir(entry.path):
                if sub_entry.is_file(follow_symlinks=False) and is_probe_tmp_file(sub_entry.name):
                    yield sub_entry.path


def owns_probe_cleanup(hex_modulo_range: tuple[int, int] | None) -> bool:
    """Return whether the crawler holding ``hex_modulo_range`` cleans probe temp files.

    Probe temp files sit outside the hex-bucket space the crawlers shard on, so
    exactly one crawler must handle them instead of every crawler racing on the
    same path: the one holding hex modulo 0.
    """
    if hex_modulo_range is None:
        return True
    return hex_modulo_range[0] == 0


def sweep_stale_tmp_files(
    candidates: list[str],
    *,
    min_age_seconds: float,
    batch_size: int,
    dry_run: bool,
    logger: logging.Logger,
    folder_queue: Any = None,
    now: float | None = None,
) -> tuple[int, int]:
    """Remove the stale temp files among ``candidates``; return (deleted, skipped_recent).

    Deliberately independent of the deletion event: an abandoned temp file is
    garbage whether or not the PVC is under pressure, and it keeps its bucket
    directory from being reaped.

    Staleness is re-stat'ed for each batch rather than once up front, so a file
    a writer touches while an earlier batch is being removed is left alone. With
    a large candidate list and a small batch size the gap between the decision
    and the unlink would otherwise grow without bound.

    Deletion reuses the deleter's batch path, so DRY_RUN is honoured and
    failures are logged and non-fatal: anything left behind is retried on the
    next sweep. ``check_access_time`` is off: eligibility here is modification
    age against the temp-file threshold, which is independent of the cache-block
    access-age guard, and a temp file has no reader whose atime would matter.
    Temp files never carry a block hash, so no BlockRemoved event is published
    for them.
    """
    if min_age_seconds <= 0 or not candidates:
        return 0, 0

    step = max(batch_size, 1)
    deleted = 0
    skipped_recent = 0

    for start in range(0, len(candidates), step):
        chunk = candidates[start : start + step]
        # A fresh clock and a fresh stat per batch: the file may have been
        # touched since this sweep started.
        batch_now = time.time() if now is None else now
        batch = [p for p in chunk if is_stale_tmp_file(p, min_age_seconds, batch_now)]
        skipped_recent += len(chunk) - len(batch)
        if not batch:
            continue
        removed, _, _ = delete_batch(
            batch,
            dry_run,
            logger,
            folder_queue=folder_queue,
            check_access_time=False,
        )
        deleted += removed

    if deleted or skipped_recent:
        logger.debug(
            f"Temp cleanup: deleted={deleted}, skipped_recent={skipped_recent}, "
            f"min_age={min_age_seconds / MINUTES_TO_SECONDS:.1f}min"
        )
    return deleted, skipped_recent


class TmpCleanup:
    """Bounded, pause-tolerant removal of stale vLLM temp files for one crawler.

    Two things this has to get right, both of them about *when* the sweep runs:

    Memory - candidates are buffered only up to ``chunk_size`` and swept as soon
    as that bound is reached, so a cache carrying many orphaned temp files
    cannot make discovery grow a path list the size of the cache.

    Progress - ``tick`` is called while traversal is paused as well as at the
    end of each crawl. Since #741 a full cache-candidate queue holds traversal
    indefinitely while deletion is off, so cleanup that waited for the crawl to
    finish would never run on a busy cache; an abandoned temp file is garbage
    regardless of disk pressure.

    Probe temp files are rescanned from the cache root rather than discovered by
    the walker, so only the owning crawler does it (``owns_probe_cleanup``) and
    only every ``probe_interval_seconds``, which keeps a pause tick cheap.
    """

    def __init__(
        self,
        *,
        cache_path: Path,
        min_age_seconds: float,
        batch_size: int,
        dry_run: bool,
        logger: logging.Logger,
        folder_queue: Any = None,
        owns_probe_files: bool = False,
        chunk_size: int = TMP_CANDIDATE_CHUNK_SIZE,
        probe_interval_seconds: float = TMP_PROBE_SWEEP_INTERVAL_SECONDS,
    ):
        self._cache_path = cache_path
        self._min_age_seconds = min_age_seconds
        self._batch_size = batch_size
        self._dry_run = dry_run
        self._logger = logger
        self._folder_queue = folder_queue
        self._owns_probe_files = owns_probe_files
        self._chunk_size = max(chunk_size, 1)
        self._probe_interval_seconds = probe_interval_seconds
        self._pending: list[str] = []
        self._last_probe_sweep = 0.0
        self.deleted = 0
        self.skipped_recent = 0

    @property
    def pending(self) -> int:
        """Number of discovered candidates not yet swept."""
        return len(self._pending)

    def on_discovered(self, paths: list[str]):
        """Take the temp files found in one bucket; sweep once the bound is reached."""
        self._pending.extend(paths)
        if len(self._pending) >= self._chunk_size:
            self.flush()

    def flush(self):
        """Sweep whatever has been discovered so far."""
        if not self._pending:
            return
        pending = self._pending
        self._pending = []
        self._sweep(pending)

    def tick(self, force_probe: bool = False):
        """Make progress now: used at pause points and at the end of a crawl."""
        self.flush()
        if not self._owns_probe_files:
            return
        now = time.time()
        if force_probe or now - self._last_probe_sweep >= self._probe_interval_seconds:
            self._last_probe_sweep = now
            self._sweep(list(iter_probe_tmp_files(self._cache_path)))

    def _sweep(self, paths: list[str]):
        deleted, skipped_recent = sweep_stale_tmp_files(
            paths,
            min_age_seconds=self._min_age_seconds,
            batch_size=self._batch_size,
            dry_run=self._dry_run,
            logger=self._logger,
            folder_queue=self._folder_queue,
        )
        self.deleted += deleted
        self.skipped_recent += skipped_recent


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
            if time.time() - os.stat(folder_path).st_mtime < min_age_seconds:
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
    on_tmp_files_discovered: Any = None,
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

    If on_tmp_files_discovered is given, vLLM block temp files
    (``<hash>.bin_<random>.tmp``) seen in the same scandir pass are reported to
    it instead of being yielded, so they never enter the disk-pressure deletion
    queue. They are reported one bucket at a time, once that bucket's scandir
    has been drained: the callback may unlink them straight away without racing
    an open directory iterator, and the buffer never holds more than a single
    bucket's worth of paths. Staleness is decided by the caller.

    Yields Path objects.
    """
    if not cache_path.exists():
        logger.warning(f"cache_path does not exist: {cache_path}")
        return

    modulo_range_min, modulo_range_max = hex_modulo_range if hex_modulo_range else (0, HEX_MODULO_BASE - 1)

    for rank_dir in _iter_rank_dirs(cache_path):
        # If the rank directory itself is empty, queue it!
        if is_dir_empty(rank_dir.path):
            queue_folder(rank_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds)
            continue

        has_hex3_dirs = False
        # Iterate first-level hex buckets (hex_bucket_len hex chars).
        for hex3_dir in safe_scandir(rank_dir.path):
            if not hex3_dir.is_dir() or len(hex3_dir.name) != hex_bucket_len:
                continue
            has_hex3_dirs = True

            # Apply hex modulo filtering before listing the bucket, so each crawler
            # only opens the buckets of its own shard.
            hex_int = hex_to_int(hex3_dir.name)
            if hex_int is None:
                continue
            hex_mod = hex_int % HEX_MODULO_BASE
            if not (modulo_range_min <= hex_mod <= modulo_range_max):
                continue

            # If the hex3 directory itself is empty, queue it!
            if is_dir_empty(hex3_dir.path):
                queue_folder(hex3_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds)
                continue

            has_hex2_dirs = False
            # Iterate second-level buckets ({hh}_g{group_idx} or similar).
            for hex2_dir in safe_scandir(hex3_dir.path):
                if not hex2_dir.is_dir():
                    continue
                has_hex2_dirs = True

                has_bin_files = False
                bucket_tmp_files: list[str] = []
                for bin_file_entry in safe_scandir(hex2_dir.path):
                    if bin_file_entry.is_file() and bin_file_entry.name.endswith(".bin"):
                        has_bin_files = True
                        yield Path(bin_file_entry.path)
                    elif on_tmp_files_discovered is not None and is_block_tmp_file(bin_file_entry.name):
                        # Collected, not yielded: a temp file is not a cache block,
                        # so it must not reach the deleter's queue or its events.
                        bucket_tmp_files.append(bin_file_entry.path)

                if bucket_tmp_files:
                    on_tmp_files_discovered(bucket_tmp_files)

                # A bucket holding only a stale temp file still counts as having no
                # .bin files; it stays un-rmdir-able until temp cleanup removes the
                # file, after which a later sweep reaps the directory.
                if not has_bin_files:
                    queue_folder(hex2_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds)

            if not has_hex2_dirs:
                queue_folder(hex3_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds)

        if not has_hex3_dirs:
            queue_folder(rank_dir.path, folder_queue, on_empty_folder_discovered, dir_cleanup_ttl_seconds)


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
    file_queue: multiprocessing.Queue,
    result_queue: multiprocessing.Queue,
    shutdown_event: multiprocessing.Event,
    folder_queue: Any = None,
):
    """
    Crawler process (P1-PN): Discovers files and queues them for deletion.

    Uses streaming discovery to avoid memory accumulation.
    """
    process_num = process_id + 1  # P1-PN
    log_file = config_dict.get("log_file_path")
    setup_logging(config_dict.get("log_level", "INFO"), process_num, log_file)
    logger = logging.getLogger(f"crawler_{process_num}")

    modulo_range_min, modulo_range_max = hex_modulo_range
    min_queue_size = config_dict["file_queue_min_size"]
    max_queue_size = config_dict["file_queue_maxsize"]
    access_time_threshold_seconds = config_dict["file_access_time_threshold_minutes"] * MINUTES_TO_SECONDS
    enable_tmp_cleanup = config_dict.get("enable_tmp_cleanup", False)
    tmp_min_age_seconds = config_dict.get("tmp_file_min_age_minutes", 0.0) * MINUTES_TO_SECONDS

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
    tmp_cleanup = (
        TmpCleanup(
            cache_path=cache_path,
            min_age_seconds=tmp_min_age_seconds,
            batch_size=config_dict["deletion_batch_size"],
            dry_run=config_dict["dry_run"],
            logger=logger,
            folder_queue=folder_queue,
            owns_probe_files=owns_probe_cleanup(hex_modulo_range),
        )
        if enable_tmp_cleanup
        else None
    )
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

    def on_pause():
        # Every pause point: traversal held before advancing, and a candidate
        # held across a full queue. Temp cleanup gets a chance to progress here
        # because since #741 either pause can last indefinitely.
        report_stats()
        if tmp_cleanup is not None:
            tmp_cleanup.tick()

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
                "tmp_files_deleted": tmp_cleanup.deleted if tmp_cleanup else 0,
                "tmp_files_skipped_recent": tmp_cleanup.skipped_recent if tmp_cleanup else 0,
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
                on_tmp_files_discovered=tmp_cleanup.on_discovered if tmp_cleanup else None,
            )

            for file_path in admitted_files(
                file_stream,
                get_queue_size,
                deletion_event,
                shutdown_event,
                min_queue_size,
                max_queue_size,
                on_pause,
            ):
                files_discovered += 1
                current_time = time.time()
                report_stats()

                # Check file access time - skip recently accessed files
                # Note: relatime filesystem may not update atime on every access
                # This can cause false positives (deleting "hot" files)
                try:
                    file_stat = file_path.stat()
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
                        on_pause()
                        shutdown_event.wait(QUEUE_FULL_SLEEP_SECONDS)
                        continue
                    try:
                        file_queue.put(str(file_path), timeout=QUEUE_PUT_TIMEOUT_SECONDS)
                        break
                    except queue.Full:
                        on_pause()
                else:
                    break

                files_queued += 1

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

            # The crawl is finished, so no scandir is open under the cache root.
            # Anything still buffered is swept here, together with the probe
            # files whose periodic rescan this crawl may have skipped.
            if tmp_cleanup is not None:
                tmp_cleanup.tick(force_probe=True)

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
        if shutdown_event.is_set() and isinstance(file_queue, multiprocessing.queues.Queue):
            # The deleter stops too. Queued paths are only candidates, so do not
            # wait at exit for someone to read them.
            file_queue.cancel_join_thread()
        logger.info(
            f"Crawler P{process_num} stopping - discovered {files_discovered}, "
            f"queued {files_queued}, skipped {files_skipped} (access_time), "
            f"skipped_stat_error {files_skipped_stat_error}, "
            f"queued {empty_folders_queued} empty folders for cleanup, "
            f"deleted {tmp_cleanup.deleted if tmp_cleanup else 0} stale temp files"
        )
