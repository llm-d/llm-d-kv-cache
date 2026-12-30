# PVC Evictor Configuration Guide

This document provides comprehensive configuration reference for the PVC Evictor.

## Environment Variables

All configuration is done through environment variables. These can be set directly in the deployment YAML or through Helm chart values.

### Core Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `PVC_MOUNT_PATH` | string | `/kv-cache` | Mount path of PVC in pod |
| `CACHE_DIRECTORY` | string | `kv/model-cache/models` | Subdirectory within PVC containing cache files |
| `CLEANUP_THRESHOLD` | float | `85.0` | Disk usage % to trigger deletion |
| `TARGET_THRESHOLD` | float | `70.0` | Disk usage % to stop deletion |

### Multi-Process Configuration

| Variable | Type | Default | Valid Values | Description |
|----------|------|---------|--------------|-------------|
| `NUM_CRAWLER_PROCESSES` | int | `8` | 1, 2, 4, 8, 16 | Number of crawler processes (P1-PN) |
| `LOGGER_INTERVAL_SECONDS` | float | `0.5` | > 0 | Activator monitoring interval (seconds) |
| `FILE_QUEUE_MAXSIZE` | int | `10000` | > 0 | Max items in queue when deletion is ON. The pipe behind the queue holds 1 MiB of paths (about 6,600 of 140 characters) plus what the deleter has read from it, so values above about 13,000 have no effect |
| `FILE_QUEUE_MIN_SIZE` | int | `1000` | > 0 | Pre-fill queue to this size when deletion is OFF |
| `DELETION_BATCH_SIZE` | int | `100` | > 0 | Files per deletion batch (deleter process) |
| `FILE_ACCESS_TIME_THRESHOLD_MINUTES` | float | `60.0` | >= 0 | Skip files accessed within this time (minutes) |
| `DELETER_STALL_TIMEOUT_SECONDS` | float | `300.0` | >= 0 | Replace the deleter once when a single `stat` or `unlink` runs longer than this; if it cannot be stopped or its replacement stalls too, log the deleter as unhealthy and keep monitoring. `0` disables the check |
| `CRAWLER_STALL_TIMEOUT_SECONDS` | float | `300.0` | >= 0 | Replace a crawler once when a single filesystem call (`scandir`, `stat`) runs longer than this; the next restart needs a finished sweep. Otherwise as for the deleter. `0` disables the check |

### Empty Directory Cleanup

| Variable | Type | Default | Valid Values | Description |
|----------|------|---------|--------------|-------------|
| `ENABLE_DIR_CLEANUP` | bool | `true` | true/false | Run the background folder-cleaner process (P(N+3)) that removes empty cache directories left behind after file deletion |
| `DIR_CLEANUP_TTL_SECONDS` | float | `120.0` | >= 0 | Skip queueing empty directories modified within this window, to avoid racing a writer that just created a bucket and is about to populate it |

The crawler and deleter discover empty directories and hand them to the
folder cleaner, which removes them with `os.rmdir` (a no-op if a file lands
in the directory first). Set `ENABLE_DIR_CLEANUP=false` to disable the
process entirely. When the file queue reaches its current target, crawler
traversal and new empty-directory discovery pause until capacity is available.
Already queued directories can still be cleaned; crawler statistics continue.

### Safety Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DRY_RUN` | bool | `false` | If true, simulate deletion without actually deleting files |
| `LOG_LEVEL` | string | `INFO` | Logging verbosity: DEBUG, INFO, WARNING, ERROR |
| `LOG_FILE_PATH` | string | `None` | Optional file path to write logs to (in addition to stdout) |

**Note:** `CACHE_DIRECTORY` must match the path under `shared_storage_path` where vLLM writes KV offload files (flat `<model>_<digest>_r<rank>/` layout). Verify with `find <mount>/<CACHE_DIRECTORY> -path '*_r*' -name '*.bin' | head`.

## Helm Chart Configuration

When using the Helm chart, configuration is done through `values.yaml`:

```yaml
config:
  # Threshold Configuration
  cleanupThreshold: 85.0
  targetThreshold: 70.0
  
  # Cache Configuration
  cacheDirectory: "kv/model-cache/models"
  
  # Multi-Process Configuration
  numCrawlerProcesses: 8
  loggerIntervalSeconds: 0.5
  fileQueueMaxsize: 10000
  fileQueueMinSize: 1000
  deletionBatchSize: 100
  fileAccessTimeThresholdMinutes: 60
  deleterStallTimeoutSeconds: 300
  crawlerStallTimeoutSeconds: 300
  
  # Safety Configuration
  dryRun: false
  logLevel: INFO
  logFilePath: "/tmp/evictor_all_logs.txt"
  
```

See [helm/values.yaml](helm/values.yaml) for complete Helm configuration options.

## Configuration Defaults

All default values are defined as constants in [config.py](config.py):

```python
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
DEFAULT_DELETER_STALL_TIMEOUT_SECONDS = 300.0
DEFAULT_CRAWLER_STALL_TIMEOUT_SECONDS = 300.0
```

## Advanced Configuration

### Tuning Crawler Processes

The number of crawler processes affects:
- **Parallelism**: More processes = faster file discovery
- **Resource usage**: Each process consumes CPU and memory
- **Load balancing**: Processes use hex modulo filtering to divide work

**Valid values**: 1, 2, 4, 8, 16 (must be power of 2, max 16)

**Why power-of-2?** The hex modulo filtering algorithm divides work evenly across processes using modulo 16. Power-of-2 values (1, 2, 4, 8, 16) ensure each process gets an equal share of the work. Non-power-of-2 values would result in uneven load distribution.

**Recommendations (starting points - tune based on your workload)**:
- **Small deployments** (< 1TB): 1-2 processes
- **Medium deployments** (1-10TB): 4-8 processes
- **Large deployments** (> 10TB): 8-16 processes

Monitor CPU usage and file discovery rates to optimize for your specific deployment.

### Tuning Queue Sizes

**FILE_QUEUE_MAXSIZE**: Maximum queue size when deletion is active
- Higher values = more memory usage, smoother deletion
- Lower values = less memory usage, more queue blocking
- Recommended: 10000 for most deployments

**FILE_QUEUE_MIN_SIZE**: Pre-fill queue size when deletion is inactive
- Allows fast deletion start when threshold is reached
- Should be < MAXSIZE (typically 10% of MAXSIZE)
- Recommended: 1000 for most deployments

### Tuning Deletion Batch Size

**DELETION_BATCH_SIZE**: Number of files deleted per batch
- Higher values = fewer system calls, faster deletion
- Lower values = more granular progress reporting
- Recommended: 100-1000 depending on file sizes

### Tuning Access Time Threshold

**FILE_ACCESS_TIME_THRESHOLD_MINUTES**: Skip recently accessed files
- Prevents deletion of "hot" cache files
- **Important**: Requires filesystem with accurate atime tracking
- Checked both before queueing and when preparing a deletion batch, including dry runs
- This is best effort: access-time checks do not reserve a file against concurrent readers
- **Warning**: Many filesystems use `relatime` which may not update atime on every access
- Recommended: 60 minutes for most deployments

### Dry Run Mode

Enable dry run mode for testing:
```bash
helm install pvc-evictor ./helm --set config.dryRun=true
```

In dry run mode:
- Files are discovered and queued normally
- Deletion is simulated (no actual file removal)
- All logging and metrics work as normal
- Useful for testing configuration before production deployment

## See Also

- [README.md](README.md) - Overview and features
- [QUICK_START.md](QUICK_START.md) - Deployment guide
- [ARCHITECTURE.md](ARCHITECTURE.md) - System architecture
- [helm/README.md](helm/README.md) - Helm chart documentation
