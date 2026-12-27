#!/usr/bin/env python3
"""
PVC Evictor - Multi-Process Architecture

N+2 Process Architecture:
- P1-PN: Crawler processes that discover and tag files for deletion (N configurable: 1, 2, 4, 8, or 16)
- P(N+1): Activator process that monitors disk usage and controls deletion
- P(N+2): Deleter process that performs actual file deletions
"""

import functools
import logging
import multiprocessing
import os
import signal
import sys
import time
import traceback
from pathlib import Path

from config import Config
from processes.activator import activator_process
from processes.crawler import crawler_process, get_hex_modulo_ranges
from processes.deleter import deleter_process
from processes.folder_cleaner import folder_cleaner_process
from utils.logging_helpers import (
    AGGREGATED_LOGGING_INTERVAL_SECONDS,
    log_aggregated_stats,
)
from utils.pipe_queue import BoundedPipeQueue, PipeQueue
from utils.stall import OpWatch, StallGuard
from utils.system import setup_logging

# Minimum interval between child process health checks in the monitoring loop
PROCESS_HEALTH_CHECK_INTERVAL_SECONDS = 1.0


class PVCEvictor:
    """Main evictor controller coordinating N+2 processes (N crawlers + activator + deleter)."""

    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.running = True

        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)

        # Wait for PVC mount
        self._wait_for_mount()

        # Inter-Process Communication:
        # - shutdown_event: multiprocessing.Event - shared boolean flag, all processes check this in their loops
        # - deletion_event: multiprocessing.Event - shared boolean flag, activator controls deleter via this
        # - deletion_queue: BoundedPipeQueue - FIFO queue, crawlers put files, deleter gets files
        # - result_queue: PipeQueue - FIFO queue, all processes report to main
        # - folder_queue: PipeQueue - FIFO queue, crawlers and deleter put emptied folders, folder cleaner gets them
        # Events use shared memory, queues use pipes with pickling
        #
        # The main process may kill a crawler or the deleter during a filesystem
        # call, and keeps it there until it is dead (OpWatch.hold), so it holds no
        # event lock then. The queues have no locks and stay usable for the others.

        # Initialize shared objects for IPC
        self.deletion_event = multiprocessing.Event()  # Activator controls Deleter, Crawlers check this
        self.deletion_queue = BoundedPipeQueue(
            config.file_queue_maxsize, writers=config.num_crawler_processes
        )  # Crawlers → Deleter
        self.result_queue = PipeQueue()  # All processes → Main
        self.shutdown_event = multiprocessing.Event()  # All processes check this

        # Folder Cleanup background Queue
        if config.enable_dir_cleanup:
            self.folder_queue = PipeQueue()
        else:
            self.folder_queue = None

        # Convert Config to dict for pickling (needed for multiprocessing)
        self.config_dict = self.config.to_dict()

        # The deleter records each stat/unlink here so a call that never
        # returns (a hung PVC) can be told apart from an idle deleter.
        self.deleter_watch = OpWatch()
        self.deleter_guard = StallGuard(
            "Deleter", self.deleter_watch, config.deleter_stall_timeout_seconds, self.logger
        )
        # The same for each crawler. All of them stall together on a hung PVC, so
        # the main loop waits only briefly for each one to exit.
        self.crawler_watches = [OpWatch() for _ in range(config.num_crawler_processes)]
        self.crawler_guards = [
            StallGuard(f"Crawler P{i + 1}", watch, config.crawler_stall_timeout_seconds, self.logger, join_timeout=1.0)
            for i, watch in enumerate(self.crawler_watches)
        ]

        total_procs = config.num_crawler_processes + 2
        if config.enable_dir_cleanup:
            total_procs += 1

        self.logger.info(f"PVC Cleanup Service (N+2-Process Architecture: {total_procs} total processes) initialized")
        self.logger.info(f"  Mount Path: {config.pvc_mount_path}")
        self.logger.info(f"  Cache Directory: {config.cache_directory}")
        self.logger.info(f"  Crawler Processes: {config.num_crawler_processes} (P1-P{config.num_crawler_processes})")
        activator_process_num = config.num_crawler_processes + 1
        deleter_process_num = config.num_crawler_processes + 2
        self.logger.info(f"  Activator Process: P{activator_process_num} (monitoring every {config.logger_interval}s)")
        self.logger.info(f"  Deleter Process: P{deleter_process_num} (batch size: {config.deletion_batch_size})")
        if config.enable_dir_cleanup:
            cleaner_process_num = config.num_crawler_processes + 3
            self.logger.info(f"  Folder Cleaner Process: P{cleaner_process_num} (background empty-dir removal)")
        self.logger.info(f"  Cleanup Threshold: {config.cleanup_threshold}%")
        self.logger.info(f"  Target Threshold: {config.target_threshold}%")
        self.logger.info(
            f"  File Queue: MINQ={config.file_queue_min_size} (pre-fill when OFF), "
            f"MAXQ={config.file_queue_maxsize} (max when ON)"
        )

    def _wait_for_mount(self):
        """Wait for PVC mount to be ready."""
        max_wait = 60
        wait_interval = 2
        waited = 0

        while waited < max_wait:
            try:
                if os.path.exists(self.config.pvc_mount_path):
                    self.logger.info(f"PVC mount path is ready: {self.config.pvc_mount_path}")
                    return
            except OSError as exc:
                # Continue retrying, but log the error to aid diagnostics.
                self.logger.warning(
                    "Error while checking PVC mount path '%s': %s",
                    self.config.pvc_mount_path,
                    exc,
                )

            time.sleep(wait_interval)
            waited += wait_interval
            self.logger.info(f"Still waiting for mount... ({waited}s/{max_wait}s)")

        self.logger.error(f"PVC mount path not available after {max_wait}s")
        sys.exit(1)

    def _signal_handler(self, signum, frame):
        """
        Handle shutdown signals gracefully.

        This handler is called when Kubernetes/kubelet sends SIGTERM (or user sends SIGINT).
        It coordinates graceful shutdown across all processes:

        1. Sets shutdown_event - All child processes check this in their loops and exit
        2. Clears deletion_event - Immediately stops any ongoing deletion operations
        3. Sets running = False - Causes main loop to exit
        4. Main process then waits for all child processes in run() finally block

        (NOT hardcoded control - it's a description of how we use the event)
        """
        self.logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.running = False
        self.shutdown_event.set()  # Signal all processes to shutdown
        self.deletion_event.clear()  # Stop deletion immediately

    def _start_crawler(self, index: int, hex_range: tuple[int, int], cache_path: Path) -> multiprocessing.Process:
        """Starts a crawler. A previous crawler with this index must have exited."""
        self.crawler_watches[index].clear()
        process = multiprocessing.Process(
            target=crawler_process,
            args=(
                index,
                hex_range,
                cache_path,
                self.config_dict,
                self.deletion_event,
                self.deletion_queue.writer(index),
                self.result_queue,
                self.shutdown_event,
                self.folder_queue,
                self.crawler_watches[index],
            ),
            name=f"Crawler-P{index + 1}",
        )
        process.start()
        return process

    def _start_deleter(self, process_num: int, cache_path: Path) -> multiprocessing.Process:
        """Starts the deleter. A previous deleter must have exited."""
        self.deleter_watch.clear()
        process = multiprocessing.Process(
            target=deleter_process,
            args=(
                process_num,
                cache_path,
                self.config_dict,
                self.deletion_event,
                self.deletion_queue,
                self.result_queue,
                self.shutdown_event,
                self.folder_queue,
                self.deleter_watch,
            ),
            name=f"Deleter-P{process_num}",
        )
        process.start()
        return process

    def run(self):
        """Main coordination loop - spawns and manages all processes."""
        total_processes = self.config.num_crawler_processes + 2
        if self.config.enable_dir_cleanup:
            total_processes += 1
        self.logger.info(f"Starting {total_processes}-process evictor service...")

        cache_path = Path(self.config.pvc_mount_path) / self.config.cache_directory

        # Get hex modulo ranges for crawlers
        hex_ranges = get_hex_modulo_ranges(self.config.num_crawler_processes)

        # Spawn P1-PN: Crawler processes (N = num_crawler_processes)
        crawler_processes = []
        for i in range(self.config.num_crawler_processes):
            hex_range = hex_ranges[i]
            crawler_processes.append(self._start_crawler(i, hex_range, cache_path))
            # Convert decimal range to hex characters for clarity
            modulo_range_min, modulo_range_max = hex_range[0], hex_range[1]
            if modulo_range_min == modulo_range_max:
                hex_chars = f"'{format(modulo_range_min, 'x')}'"
            else:
                hex_chars = f"'{format(modulo_range_min, 'x')}'-'{format(modulo_range_max, 'x')}'"
            self.logger.info(
                f"Started crawler P{i + 1} (hex %16 in [{modulo_range_min}, {modulo_range_max}], hex: {hex_chars})"
            )

        # Spawn P(N+1): Activator process
        activator_process_num = self.config.num_crawler_processes + 1
        activator_process_obj = multiprocessing.Process(
            target=activator_process,
            args=(
                activator_process_num,
                self.config.pvc_mount_path,
                self.config.cleanup_threshold,
                self.config.target_threshold,
                self.config.logger_interval,
                self.deletion_event,
                self.result_queue,
                self.shutdown_event,
                self.config_dict,
            ),
            name=f"Activator-P{activator_process_num}",
        )
        activator_process_obj.start()
        self.logger.info(f"Started activator P{activator_process_num}")

        # Spawn P(N+2): Deleter process
        deleter_process_num = self.config.num_crawler_processes + 2
        deleter_process_obj = self._start_deleter(deleter_process_num, cache_path)
        self.logger.info(f"Started deleter P{deleter_process_num}")

        # Spawn P(N+3): Folder Cleaner background process (if enabled)
        folder_cleaner_process_obj = None
        if self.config.enable_dir_cleanup:
            cleaner_process_num = self.config.num_crawler_processes + 3
            folder_cleaner_process_obj = multiprocessing.Process(
                target=folder_cleaner_process,
                args=(
                    cleaner_process_num,
                    self.folder_queue,
                    self.result_queue,
                    self.shutdown_event,
                    self.config_dict,
                ),
                name=f"FolderCleaner-P{cleaner_process_num}",
            )
            folder_cleaner_process_obj.start()
            self.logger.info(f"Started folder cleaner P{cleaner_process_num}")

        # Monitor processes and handle results
        # Aggregated logging state
        crawler_stats = {}  # {process_num: {stats_dict}}
        activator_stats = {}  # {process_num: {stats_dict}}
        deleter_stats = {}  # {process_num: {stats_dict}}
        folder_cleaner_stats = {}  # {process_num: {stats_dict}}
        last_aggregated_log_time = time.time()
        last_health_check_time = 0.0

        try:
            while self.running:
                try:
                    # Check for deletion results
                    result = self.result_queue.get(timeout=5.0)
                    result_type, *data = result

                    if result_type == "progress":
                        files_deleted, bytes_freed = data
                        # Update deleter stats for aggregated logging
                        deleter_process_num = self.config.num_crawler_processes + 2
                        deleter_stats[deleter_process_num] = {
                            "files_deleted": files_deleted,
                            "bytes_freed": bytes_freed,
                        }
                    elif result_type == "done":
                        files_deleted, bytes_freed = data
                        self.logger.info(
                            f"Deletion complete: {files_deleted} files, {bytes_freed / (1024**3):.2f}GB freed"
                        )
                    elif result_type == "crawler_stats":
                        process_num, stats = data
                        crawler_stats[process_num] = stats
                    elif result_type == "activator_stats":
                        process_num, stats = data
                        activator_stats[process_num] = stats
                    elif result_type == "folder_cleaner_stats":
                        process_num, stats = data
                        folder_cleaner_stats[process_num] = stats

                    # Periodically log aggregated stats
                    current_time = time.time()
                    if current_time - last_aggregated_log_time >= AGGREGATED_LOGGING_INTERVAL_SECONDS:
                        log_aggregated_stats(
                            self.logger,
                            crawler_stats,
                            activator_stats,
                            deleter_stats,
                            self.config.cleanup_threshold,
                            self.config.target_threshold,
                            folder_cleaner_stats,
                        )
                        last_aggregated_log_time = current_time

                except Exception:
                    # Timeout or queue empty - continue monitoring
                    pass

                # Check if processes are still alive. This runs on every loop
                # iteration so that a steady stream of results (for example,
                # deleter progress during deletion) cannot starve it.
                # Once shutdown has begun, a child that exited did not die.
                current_time = time.time()
                if self.running and current_time - last_health_check_time >= PROCESS_HEALTH_CHECK_INTERVAL_SECONDS:
                    last_health_check_time = current_time
                    activator_process_num = self.config.num_crawler_processes + 1
                    if not activator_process_obj.is_alive():
                        self.logger.error(f"Activator P{activator_process_num} died, restarting...")
                        activator_process_obj = multiprocessing.Process(
                            target=activator_process,
                            args=(
                                activator_process_num,
                                self.config.pvc_mount_path,
                                self.config.cleanup_threshold,
                                self.config.target_threshold,
                                self.config.logger_interval,
                                self.deletion_event,
                                self.result_queue,
                                self.shutdown_event,
                                self.config_dict,
                            ),
                            name=f"Activator-P{activator_process_num}",
                        )
                        activator_process_obj.start()

                    deleter_process_num = self.config.num_crawler_processes + 2
                    if not deleter_process_obj.is_alive():
                        self.logger.error(f"Deleter P{deleter_process_num} died, restarting...")
                        deleter_process_obj = self._start_deleter(deleter_process_num, cache_path)
                    else:
                        deleter_process_obj = self.deleter_guard.check(
                            deleter_process_obj,
                            functools.partial(self._start_deleter, deleter_process_num, cache_path),
                        )

                    if (
                        self.config.enable_dir_cleanup
                        and folder_cleaner_process_obj
                        and not folder_cleaner_process_obj.is_alive()
                    ):
                        cleaner_process_num = self.config.num_crawler_processes + 3
                        self.logger.error(f"Folder Cleaner P{cleaner_process_num} died, restarting...")
                        folder_cleaner_process_obj = multiprocessing.Process(
                            target=folder_cleaner_process,
                            args=(
                                cleaner_process_num,
                                self.folder_queue,
                                self.result_queue,
                                self.shutdown_event,
                                self.config_dict,
                            ),
                            name=f"FolderCleaner-P{cleaner_process_num}",
                        )
                        folder_cleaner_process_obj.start()

                    # Check and restart crawler processes
                    for i, crawler_proc in enumerate(crawler_processes):
                        start_crawler = functools.partial(self._start_crawler, i, hex_ranges[i], cache_path)
                        if not crawler_proc.is_alive():
                            hex_range = hex_ranges[i]
                            self.logger.error(
                                f"Crawler P{i + 1} died (exitcode={crawler_proc.exitcode}), "
                                f"restarting (hex %16 in [{hex_range[0]}, {hex_range[1]}])..."
                            )
                            crawler_processes[i] = start_crawler()
                            self.logger.info(f"Restarted crawler P{i + 1}")
                        else:
                            crawler_processes[i] = self.crawler_guards[i].check(crawler_proc, start_crawler)

        except KeyboardInterrupt:
            self.logger.warning("Shutdown requested, stopping all processes...")

        finally:
            # Graceful shutdown
            self.logger.info("Shutting down all processes...")
            self.shutdown_event.set()
            self.deletion_event.clear()

            # Wait for processes to finish
            for process in crawler_processes:
                process.join(timeout=10)
                if process.is_alive():
                    self.logger.warning(f"Process {process.name} did not terminate, forcing...")
                    process.terminate()
                    process.join(timeout=5)

            activator_process_obj.join(timeout=10)
            if activator_process_obj.is_alive():
                activator_process_obj.terminate()
                activator_process_obj.join(timeout=5)

            deleter_process_obj.join(timeout=30)  # Give deleter more time to finish batch
            if deleter_process_obj.is_alive():
                self.logger.warning(f"Deleter P{deleter_process_num} did not terminate, forcing...")
                deleter_process_obj.terminate()
                deleter_process_obj.join(timeout=5)

            if self.config.enable_dir_cleanup and folder_cleaner_process_obj:
                cleaner_process_num = self.config.num_crawler_processes + 3
                folder_cleaner_process_obj.join(timeout=10)
                if folder_cleaner_process_obj.is_alive():
                    self.logger.warning(f"Folder Cleaner P{cleaner_process_num} did not terminate, forcing...")
                    folder_cleaner_process_obj.terminate()
                    folder_cleaner_process_obj.join(timeout=5)

            self.logger.info("All processes stopped")


def main():
    """Main entry point."""
    print("PVC Evictor starting...", flush=True)

    try:
        config = Config.from_env()
        setup_logging(config.log_level, None, config.log_file_path)

        # Validate crawler count before creating evictor
        try:
            get_hex_modulo_ranges(config.num_crawler_processes)
        except ValueError as e:
            print(f"ERROR: {e}", flush=True)
            sys.exit(1)

        total_procs = config.num_crawler_processes + 2
        if config.enable_dir_cleanup:
            total_procs += 1

        print(
            f"Configuration loaded: PVC={config.pvc_mount_path}, "
            f"Crawlers={config.num_crawler_processes}, "
            f"DirCleanup={config.enable_dir_cleanup}, "
            f"Total Processes={total_procs}",
            flush=True,
        )

        evictor = PVCEvictor(config)
        print("PVC Evictor initialized, starting coordination loop...", flush=True)
        evictor.run()
    except Exception as e:
        print(f"FATAL ERROR during startup: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
