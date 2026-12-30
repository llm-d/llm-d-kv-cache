"""Deleter process for batch file deletion."""

import contextlib
import json
import logging
import multiprocessing
import os
import re
import threading
import time
from itertools import islice
from pathlib import Path
from typing import Any

from config import DEFAULT_FILE_ACCESS_TIME_THRESHOLD_MINUTES
from utils.file_age import is_recently_accessed
from utils.stall import OpWatch, watched
from utils.system import setup_logging

# Constants for timing
PARTIAL_BATCH_TIMEOUT_SECONDS = 5.0  # Process partial batch after N seconds of inactivity

_model_name_cache: dict[str, str] = {}
# Base dirs whose config.json could not be read, mapped to the monotonic time
# of the failed read. Failures are retried after MODEL_NAME_RETRY_SECONDS so a
# transient read error does not stop BlockRemoved events for that model.
_model_name_misses: dict[str, float] = {}
MODEL_NAME_RETRY_SECONDS = 30.0
# config.json is read in a thread, because a read on an unhealthy PVC can block for good. The deleter waits
# this long for it and then goes on without the name.
MODEL_NAME_READ_TIMEOUT_SECONDS = 5.0
_model_name_reads: dict[str, threading.Thread] = {}

# Deleted blocks whose BlockRemoved event waits for the model name, by base dir. The dicts keep each path once,
# in order.
_unsent_removals: dict[str, dict[str, None]] = {}
MAX_UNSENT_REMOVALS = 100_000  # per base dir, about 22 MB; beyond that the oldest are dropped
UNSENT_REMOVALS_BATCH = 1000  # sent per pass of the deleter loop, which also checks that each file is still gone
UNSENT_REMOVALS_LOG_SECONDS = 60.0
_unsent_logged_at: dict[str, float] = {}

# Hash stem of a FileMapper file name: whole hex bytes, at least 8 (16 chars).
_BLOCK_HASH_STEM_RE = re.compile(r"(?:[0-9a-fA-F]{2}){8,}")


def extract_block_hash(file_path: str) -> int | None:
    """Extract the block hash from a file path like .../abc/de_g0/<hash_hex>.bin

    FileMapper names files with the full hash (``bytes.hex()``): 64 hex chars for
    sha256, 32 for xxhash, 16 for caches written before the full-hash naming.
    The full-width value is returned on purpose: StorageEventPublisher masks
    it to 64 bits with the same ``_hash_to_uint64`` it applies to BlockStored hashes,
    so removed and stored keys cannot drift apart. Do not truncate here.
    """
    basename = os.path.basename(file_path)
    if not basename.endswith(".bin"):
        return None

    hex_str = basename[:-4]
    if not _BLOCK_HASH_STEM_RE.fullmatch(hex_str):
        return None
    return int(hex_str, 16)


def _base_dir(file_path: str, cache_path: str) -> str | None:
    """The fingerprint dir that holds config.json for a file.

    The FileMapper layout is:
        <cache_path>/<safe_model_name>_<sha256[:12]>_r<rank>/hhh/hh_g<idx>/hash.bin
        <cache_path>/<safe_model_name>_<sha256[:12]>/config.json
    """
    try:
        relative = os.path.relpath(file_path, cache_path)
    except ValueError:
        return None

    parts = relative.split(os.sep)
    if len(parts) < 2:
        return None
    match = re.match(r"^(.+)_r\d+$", parts[0])
    return os.path.join(cache_path, match.group(1)) if match else None


def _read_model_name(base_dir_path: str) -> None:
    """Puts the original model name from config.json into the cache, or records the miss."""
    try:
        with open(os.path.join(base_dir_path, "config.json")) as f:
            config = json.load(f)
        model_name = config.get("model_name") if isinstance(config, dict) else None
    except (OSError, ValueError):
        model_name = None

    if not isinstance(model_name, str) or not model_name:
        # Only successful reads are cached for the process lifetime. A missing,
        # partially written or unreadable config.json is retried later.
        _model_name_misses[base_dir_path] = time.monotonic()
        return
    _model_name_misses.pop(base_dir_path, None)
    _model_name_cache[base_dir_path] = model_name


def _model_name(base_dir_path: str) -> str | None:
    """The model name of a base dir, or None while config.json gives none."""
    cached = _model_name_cache.get(base_dir_path)
    if cached is not None:
        return cached

    missed_at = _model_name_misses.get(base_dir_path)
    if missed_at is not None and time.monotonic() - missed_at < MODEL_NAME_RETRY_SECONDS:
        return None

    read = _model_name_reads.get(base_dir_path)
    if read is None or not read.is_alive():
        read = threading.Thread(target=_read_model_name, args=(base_dir_path,), daemon=True)
        _model_name_reads[base_dir_path] = read
        read.start()
        read.join(MODEL_NAME_READ_TIMEOUT_SECONDS)
    return _model_name_cache.get(base_dir_path)


def extract_model_name(file_path: str, cache_path: str) -> str | None:
    """The original model name of a cached file, from the config.json of its base dir."""
    base_dir_path = _base_dir(file_path, cache_path)
    return _model_name(base_dir_path) if base_dir_path is not None else None


def _publish_removed(publisher: Any, model: str, paths: list[str], logger: logging.Logger) -> None:
    hashes = [h for h in map(extract_block_hash, paths) if h is not None]
    try:
        publisher.publish_blocks_removed(hashes, model_name=model)
    except Exception:
        logger.warning("Failed to publish deletion events", exc_info=True)


def publish_removed_blocks(paths: list[str], cache_path: str, publisher: Any, logger: logging.Logger) -> None:
    """Publishes a BlockRemoved event for each deleted block, or keeps it until the model name is known."""
    by_model: dict[str, list[str]] = {}
    for path in paths:
        if extract_block_hash(path) is None:
            continue
        model = extract_model_name(path, cache_path)
        if model is not None:
            by_model.setdefault(model, []).append(path)
            continue
        base_dir_path = _base_dir(path, cache_path)
        if base_dir_path is None:
            continue
        unsent = _unsent_removals.setdefault(base_dir_path, {})
        unsent[path] = None
        if len(unsent) > MAX_UNSENT_REMOVALS:
            del unsent[next(iter(unsent))]
    for model, model_paths in by_model.items():
        _publish_removed(publisher, model, model_paths, logger)

    now = time.monotonic()
    for base_dir_path, unsent in _unsent_removals.items():
        if now - _unsent_logged_at.get(base_dir_path, -UNSENT_REMOVALS_LOG_SECONDS) >= UNSENT_REMOVALS_LOG_SECONDS:
            _unsent_logged_at[base_dir_path] = now
            logger.warning(
                "%d BlockRemoved events wait for the model name in %s/config.json (%d are kept at most)",
                len(unsent),
                base_dir_path,
                MAX_UNSENT_REMOVALS,
            )


def send_unsent_removals(publisher: Any, logger: logging.Logger, op_watch: OpWatch | None = None) -> None:
    """Publishes kept BlockRemoved events of base dirs whose model name is known by now."""
    for base_dir_path in list(_unsent_removals):
        model = _model_name(base_dir_path)
        if model is None:
            continue
        unsent = _unsent_removals[base_dir_path]
        batch = list(islice(unsent, UNSENT_REMOVALS_BATCH))
        gone, unknown = [], []
        for path in batch:
            del unsent[path]
            # A block may have been stored again since. Its removal must not follow the new BlockStored event.
            try:
                watched(op_watch, path, os.stat)
            except (FileNotFoundError, NotADirectoryError):
                gone.append(path)
            except OSError:
                unknown.append(path)
        unsent.update(dict.fromkeys(unknown))  # checked again in a later pass
        if not unsent:
            del _unsent_removals[base_dir_path]
            _unsent_logged_at.pop(base_dir_path, None)
        if gone:
            _publish_removed(publisher, model, gone, logger)
        if len(unknown) < len(batch):
            logger.info("Sent %d late BlockRemoved events for %s, %d are left", len(gone), model, len(unsent))


def delete_batch(
    file_paths: list[str],
    dry_run: bool,
    logger: logging.Logger,
    folder_queue: Any = None,
    *,
    file_access_time_threshold_minutes: float = DEFAULT_FILE_ACCESS_TIME_THRESHOLD_MINUTES,
    op_watch: OpWatch | None = None,
) -> tuple[int, int, list[str]]:
    """
    Delete a batch of files with os.unlink.

    Files that fail to delete are skipped and retried by a later crawl.

    On success, the parent directory of each deleted file is offered to
    folder_queue (if provided) so the folder cleaner can reap it once empty.

    Each stat and unlink is recorded on op_watch (if provided) so the main
    process can tell a call that never returns from an idle deleter, and each
    deleted file (in a dry run, each file it would delete) as progress.

    Returns: (files_deleted, bytes_freed, deleted_paths)
    """
    deleted_paths = []
    freed = 0
    cold = 0
    hot_skipped = 0
    access_time_threshold_seconds = file_access_time_threshold_minutes * 60.0
    now = time.time()

    # Candidates may have become hot while waiting in the queue. Recheck the
    # age right before each unlink, reusing the stat that gives the size. This
    # is not atomic with unlink, and still depends on the filesystem/connector
    # reporting accurate atime.
    for path_str in file_paths:
        try:
            stat = watched(op_watch, path_str, os.stat)
        except OSError:
            continue
        if is_recently_accessed(stat.st_atime, now, access_time_threshold_seconds):
            hot_skipped += 1
            continue
        cold += 1
        if dry_run:
            if op_watch is not None:
                op_watch.advance()
            continue
        try:
            watched(op_watch, path_str, os.unlink)
        except FileNotFoundError:
            continue
        except OSError as e:
            logger.debug("Failed to delete %s: %s", path_str, e)
            continue
        deleted_paths.append(path_str)
        freed += stat.st_size
        if op_watch is not None:
            op_watch.advance()

    if hot_skipped:
        logger.info("Skipped %d recently accessed candidates in deletion batch", hot_skipped)

    if dry_run:
        if cold:
            logger.debug(f"[DRY RUN] Would delete {cold} files")
        return cold, 0, []

    # Offer each freshly-emptied parent directory to the folder cleaner.
    # os.rmdir in the cleaner is a no-op if another file lands there first.
    if folder_queue is not None:
        for parent in {os.path.dirname(f) for f in deleted_paths}:
            with contextlib.suppress(Exception):
                folder_queue.put_nowait(parent)
    if len(deleted_paths) < cold:
        logger.info("Deleted %d of %d files in batch", len(deleted_paths), cold)
    return len(deleted_paths), freed, deleted_paths


def delete_file_batch(
    batch: list[str],
    dry_run: bool,
    logger: logging.Logger,
    process_id: str,
    total_files_deleted: int,
    total_bytes_freed: int,
    prev_batch_time: float | None,
    result_queue: multiprocessing.Queue,
    folder_queue: Any = None,
    event_publisher=None,
    cache_path=None,
    *,
    file_access_time_threshold_minutes: float = DEFAULT_FILE_ACCESS_TIME_THRESHOLD_MINUTES,
    op_watch: OpWatch | None = None,
) -> tuple[int, int, float]:
    """
    Process a batch of files for deletion and report progress to main process.

    Returns: (updated_total_files_deleted, updated_total_bytes_freed, batch_start_time)
    """
    batch_start_time = time.time()
    deleted, freed, deleted_paths = delete_batch(
        batch,
        dry_run,
        logger,
        folder_queue=folder_queue,
        file_access_time_threshold_minutes=file_access_time_threshold_minutes,
        op_watch=op_watch,
    )

    if deleted_paths and event_publisher is not None and cache_path is not None:
        publish_removed_blocks(deleted_paths, str(cache_path), event_publisher, logger)

    total_files_deleted += deleted
    total_bytes_freed += freed

    # Report progress to result_queue for aggregated logging in main process
    with contextlib.suppress(Exception):
        result_queue.put(
            ("progress", total_files_deleted, total_bytes_freed),
            timeout=1.0,
        )

    return total_files_deleted, total_bytes_freed, batch_start_time


def deleter_process(
    process_num: int,
    cache_path: Path,
    config_dict: dict,
    deletion_event: multiprocessing.Event,
    file_queue: multiprocessing.Queue,
    result_queue: multiprocessing.Queue,
    shutdown_event: multiprocessing.Event,
    folder_queue: Any = None,
    op_watch: OpWatch | None = None,
):
    """
    Deleter process (P(N+2)): Deletes files (when deletion_event is set) from queue in batches.
    """
    log_file = config_dict.get("log_file_path")
    setup_logging(config_dict.get("log_level", "INFO"), process_num, log_file)
    logger = logging.getLogger("deleter")

    process_id = f"P{process_num}"

    batch_size = config_dict["deletion_batch_size"]
    dry_run = config_dict["dry_run"]
    file_access_time_threshold_minutes = config_dict["file_access_time_threshold_minutes"]

    logger.info(f"Deleter P{process_num} started - batch size: {batch_size}, dry_run: {dry_run}")

    total_files_deleted = 0
    total_bytes_freed = 0
    current_batch = []
    prev_batch_time = None
    last_batch_check_time = time.time()
    partial_batch_timeout = PARTIAL_BATCH_TIMEOUT_SECONDS
    last_idle_log_time = 0.0

    event_publisher = None
    endpoint = config_dict.get("storage_events_endpoint", "")

    if endpoint:
        try:
            from llmd_fs_backend.event_publisher import (
                StorageEventPublisher,
                StorageMedium,
            )

            event_publisher = StorageEventPublisher(
                endpoint=endpoint,
                medium=StorageMedium.SHARED_STORAGE,
            )
            logger.info(
                "Storage event publisher created: endpoint=%s",
                endpoint,
            )
        except Exception:
            logger.warning("Failed to create storage event publisher", exc_info=True)

    try:
        while not shutdown_event.is_set():
            if event_publisher is not None and not current_batch:  # once per deletion batch
                send_unsent_removals(event_publisher, logger, op_watch)
            # Only process when deletion is ON
            if deletion_event.is_set():
                try:
                    # Try to get file from queue
                    try:
                        file_path_str = file_queue.get(timeout=1.0)
                        current_batch.append(file_path_str)
                        last_batch_check_time = time.time()

                        # Delete batch when full
                        if len(current_batch) >= batch_size:
                            total_files_deleted, total_bytes_freed, prev_batch_time = delete_file_batch(
                                current_batch,
                                dry_run,
                                logger,
                                process_id,
                                total_files_deleted,
                                total_bytes_freed,
                                prev_batch_time,
                                result_queue,
                                folder_queue,
                                event_publisher,
                                cache_path,
                                file_access_time_threshold_minutes=file_access_time_threshold_minutes,
                                op_watch=op_watch,
                            )
                            current_batch = []

                    except Exception:
                        # Queue empty or timeout - check if we should process partial batch
                        # Sleep only when queue is empty to prevent busy-waiting
                        time.sleep(0.1)

                    # Process partial batch if:
                    # 1. We have files in batch AND
                    # 2. (Batch is full - already handled above OR enough time has passed OR queue is empty)
                    current_time = time.time()
                    time_since_last_check = current_time - last_batch_check_time
                    queue_empty = False
                    try:
                        queue_empty = file_queue.empty()
                    except Exception as e:
                        # If we can't check queue status, assume it's not empty and continue
                        logger.debug(f"Failed to check queue empty status: {e}")
                        queue_empty = False

                    should_process_partial = current_batch and (
                        (time_since_last_check >= partial_batch_timeout) or queue_empty
                    )

                    if should_process_partial:
                        total_files_deleted, total_bytes_freed, prev_batch_time = delete_file_batch(
                            current_batch,
                            dry_run,
                            logger,
                            process_id,
                            total_files_deleted,
                            total_bytes_freed,
                            prev_batch_time,
                            result_queue,
                            folder_queue,
                            event_publisher,
                            cache_path,
                            file_access_time_threshold_minutes=file_access_time_threshold_minutes,
                            op_watch=op_watch,
                        )
                        current_batch = []
                        last_batch_check_time = current_time

                except Exception as e:
                    logger.exception(f"Deleter P{process_num} error processing queue: {e}")
                    time.sleep(1.0)
            else:
                # Deletion is OFF - clear any pending batch and wait
                if current_batch:
                    logger.debug(f"Deletion OFF - clearing {len(current_batch)} pending files")
                    current_batch = []
                # Log idle status periodically (every 30 seconds)
                current_time = time.time()
                if current_time - last_idle_log_time >= 30.0:
                    logger.debug("Deletion OFF - waiting for trigger")
                    last_idle_log_time = current_time
                time.sleep(0.5)

        # Delete remaining batch on shutdown
        if current_batch:
            total_files_deleted, total_bytes_freed, prev_batch_time = delete_file_batch(
                current_batch,
                dry_run,
                logger,
                process_id,
                total_files_deleted,
                total_bytes_freed,
                prev_batch_time,
                result_queue,
                folder_queue,
                event_publisher,
                cache_path,
                file_access_time_threshold_minutes=file_access_time_threshold_minutes,
                op_watch=op_watch,
            )

    except Exception as e:
        logger.exception(f"Deleter P{process_num} error: {e}")
    finally:
        logger.info(
            f"Deleter P{process_num} stopping - deleted {total_files_deleted} files, "
            f"{total_bytes_freed / (1024**3):.2f}GB"
        )
        with contextlib.suppress(Exception):
            result_queue.put(("done", total_files_deleted, total_bytes_freed), timeout=1.0)
