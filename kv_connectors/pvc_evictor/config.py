"""Configuration management for PVC Evictor."""

import os
from dataclasses import dataclass

# Default configuration values
DEFAULT_PVC_MOUNT_PATH = "/kv-cache"
DEFAULT_CLEANUP_THRESHOLD = 85.0
DEFAULT_TARGET_THRESHOLD = 70.0
DEFAULT_CACHE_DIRECTORY = "kv/model-cache/models"
DEFAULT_DRY_RUN = False
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_NUM_CRAWLER_PROCESSES = 8
DEFAULT_LOGGER_INTERVAL = 0.5
DEFAULT_FILE_QUEUE_MAXSIZE = 10000
DEFAULT_FILE_QUEUE_MIN_SIZE = 1000
DEFAULT_DELETION_BATCH_SIZE = 100
DEFAULT_FILE_ACCESS_TIME_THRESHOLD_MINUTES = 60.0
DEFAULT_HEX_BUCKET_LEN = 3
DEFAULT_STORAGE_EVENTS_ENDPOINT = ""
DEFAULT_ENABLE_DIR_CLEANUP = True
DEFAULT_DIR_CLEANUP_TTL_SECONDS = 120.0
DEFAULT_DELETER_STALL_TIMEOUT_SECONDS = 300.0
DEFAULT_ENABLE_TMP_CLEANUP = False
DEFAULT_TMP_FILE_MIN_AGE_MINUTES = 1440.0


@dataclass
class Config:
    """Configuration loaded from environment variables.
    Environment variables are used instead of CLI arguments.
    """

    pvc_mount_path: str  # Mount path of PVC in pod (default: /kv-cache)
    cleanup_threshold: float  # Disk usage % to trigger deletion (default: 85.0)
    target_threshold: float  # Disk usage % to stop deletion (default: 70.0)
    cache_directory: str  # Subdirectory within PVC containing cache files (default: kv/model-cache/models)
    dry_run: bool  # If true, simulate deletion without actually deleting files (default: false)
    log_level: str  # Logging verbosity: DEBUG, INFO, WARNING, ERROR (default: INFO)
    num_crawler_processes: int  # P1-PN (default: 8, valid: 1, 2, 4, 8, 16)
    logger_interval: float  # P9 monitoring interval (default: 0.5s)
    file_queue_maxsize: int  # Max items in file queue (default: 10000)
    file_queue_min_size: int  # Min queue size to maintain when deletion OFF (default: 1000)
    deletion_batch_size: int  # Files per deletion batch (default: 100)
    file_access_time_threshold_minutes: float  # Skip files accessed within this time (default: 60.0 minutes)
    hex_bucket_len: int  # Number of hex chars in the first-level bucket directory (default: 3)
    enable_dir_cleanup: bool = DEFAULT_ENABLE_DIR_CLEANUP  # Enable empty directory cleanup in background
    # Skip queueing empty dirs modified within this window, to avoid racing a writer
    # that just created a bucket and is about to populate it (default: 120s)
    dir_cleanup_ttl_seconds: float = DEFAULT_DIR_CLEANUP_TTL_SECONDS
    # Replace the deleter once when one stat or unlink runs longer than this; 0 disables (default: 300s)
    deleter_stall_timeout_seconds: float = DEFAULT_DELETER_STALL_TIMEOUT_SECONDS
    # Remove stale vLLM filesystem-tier temp files (<hash>.bin_<random>.tmp and
    # .o_direct_probe_<random>.tmp). Off by default: an age check cannot prove the
    # writer is gone, so an operator must opt in. See CONFIGURATION.md.
    enable_tmp_cleanup: bool = DEFAULT_ENABLE_TMP_CLEANUP
    # Minimum modification age before a temp file is considered abandoned
    # (default: 1440.0 minutes = 24h). Must be > 0 when enable_tmp_cleanup is set.
    tmp_file_min_age_minutes: float = DEFAULT_TMP_FILE_MIN_AGE_MINUTES
    # log_file_path: Optional file logging for persistent log storage and debugging
    log_file_path: str | None = None  # Optional file path to write logs to (default: None, stdout only)
    storage_events_endpoint: str = ""  # Storage events publisher endpoint

    def to_dict(self) -> dict:
        """Convert configuration to dictionary for multiprocessing."""
        return {
            "pvc_mount_path": self.pvc_mount_path,
            "cleanup_threshold": self.cleanup_threshold,
            "target_threshold": self.target_threshold,
            "cache_directory": self.cache_directory,
            "dry_run": self.dry_run,
            "log_level": self.log_level,
            "deletion_batch_size": self.deletion_batch_size,
            "file_queue_min_size": self.file_queue_min_size,
            "file_queue_maxsize": self.file_queue_maxsize,
            "log_file_path": self.log_file_path,
            "file_access_time_threshold_minutes": self.file_access_time_threshold_minutes,
            "hex_bucket_len": self.hex_bucket_len,
            "storage_events_endpoint": self.storage_events_endpoint,
            "enable_dir_cleanup": self.enable_dir_cleanup,
            "dir_cleanup_ttl_seconds": self.dir_cleanup_ttl_seconds,
            "deleter_stall_timeout_seconds": self.deleter_stall_timeout_seconds,
            "enable_tmp_cleanup": self.enable_tmp_cleanup,
            "tmp_file_min_age_minutes": self.tmp_file_min_age_minutes,
        }

    def validate(self) -> None:
        """Raise ValueError if the configuration is internally inconsistent.

        Only checks that cannot be expressed by the types themselves live here.
        """
        if self.enable_tmp_cleanup and self.tmp_file_min_age_minutes <= 0:
            raise ValueError(
                "TMP_FILE_MIN_AGE_MINUTES must be greater than 0 when ENABLE_TMP_CLEANUP is true "
                f"(got {self.tmp_file_min_age_minutes}). A non-positive age would delete temp files "
                "that a live writer is still using."
            )

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        return cls(
            pvc_mount_path=os.getenv("PVC_MOUNT_PATH", DEFAULT_PVC_MOUNT_PATH),
            cleanup_threshold=float(os.getenv("CLEANUP_THRESHOLD", str(DEFAULT_CLEANUP_THRESHOLD))),
            target_threshold=float(os.getenv("TARGET_THRESHOLD", str(DEFAULT_TARGET_THRESHOLD))),
            cache_directory=os.getenv("CACHE_DIRECTORY", DEFAULT_CACHE_DIRECTORY),
            dry_run=os.getenv("DRY_RUN", str(DEFAULT_DRY_RUN).lower()).lower() == "true",
            log_level=os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL),
            num_crawler_processes=int(float(os.getenv("NUM_CRAWLER_PROCESSES", str(DEFAULT_NUM_CRAWLER_PROCESSES)))),
            logger_interval=float(os.getenv("LOGGER_INTERVAL_SECONDS", str(DEFAULT_LOGGER_INTERVAL))),
            file_queue_maxsize=int(float(os.getenv("FILE_QUEUE_MAXSIZE", str(DEFAULT_FILE_QUEUE_MAXSIZE)))),
            file_queue_min_size=int(float(os.getenv("FILE_QUEUE_MIN_SIZE", str(DEFAULT_FILE_QUEUE_MIN_SIZE)))),
            deletion_batch_size=int(float(os.getenv("DELETION_BATCH_SIZE", str(DEFAULT_DELETION_BATCH_SIZE)))),
            log_file_path=os.getenv("LOG_FILE_PATH", None),
            file_access_time_threshold_minutes=float(
                os.getenv(
                    "FILE_ACCESS_TIME_THRESHOLD_MINUTES",
                    str(DEFAULT_FILE_ACCESS_TIME_THRESHOLD_MINUTES),
                )
            ),
            hex_bucket_len=int(float(os.getenv("HEX_BUCKET_LEN", str(DEFAULT_HEX_BUCKET_LEN)))),
            storage_events_endpoint=os.getenv("STORAGE_EVENTS_ENDPOINT", str(DEFAULT_STORAGE_EVENTS_ENDPOINT)),
            enable_dir_cleanup=os.getenv("ENABLE_DIR_CLEANUP", str(DEFAULT_ENABLE_DIR_CLEANUP)).lower() == "true",
            dir_cleanup_ttl_seconds=float(os.getenv("DIR_CLEANUP_TTL_SECONDS", str(DEFAULT_DIR_CLEANUP_TTL_SECONDS))),
            deleter_stall_timeout_seconds=float(
                os.getenv("DELETER_STALL_TIMEOUT_SECONDS", str(DEFAULT_DELETER_STALL_TIMEOUT_SECONDS))
            ),
            enable_tmp_cleanup=os.getenv("ENABLE_TMP_CLEANUP", str(DEFAULT_ENABLE_TMP_CLEANUP)).lower() == "true",
            tmp_file_min_age_minutes=float(
                os.getenv("TMP_FILE_MIN_AGE_MINUTES", str(DEFAULT_TMP_FILE_MIN_AGE_MINUTES))
            ),
        )
