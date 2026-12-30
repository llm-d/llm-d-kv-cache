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
| `FILE_QUEUE_MAXSIZE` | int | `10000` | > 0 | Max items in queue when deletion is ON |
| `FILE_QUEUE_MIN_SIZE` | int | `1000` | > 0 | Pre-fill queue to this size when deletion is OFF |
| `DELETION_BATCH_SIZE` | int | `100` | > 0 | Files per deletion batch (deleter process) |
| `FILE_ACCESS_TIME_THRESHOLD_MINUTES` | float | `60.0` | >= 0 | Skip files accessed within this time (minutes) |
| `DELETER_STALL_TIMEOUT_SECONDS` | float | `300.0` | >= 0 | Replace the deleter once when a single `stat` or `unlink` runs longer than this; if it cannot be stopped or its replacement stalls too, log the deleter as unhealthy and keep monitoring. `0` disables the check |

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

### Stale vLLM Temp-File Cleanup

| Variable | Type | Default | Valid Values | Description |
|----------|------|---------|--------------|-------------|
| `ENABLE_TMP_CLEANUP` | bool | `false` | true/false | Remove stale temp files left by the vLLM filesystem KV tier when an engine is killed mid-write |
| `TMP_FILE_MIN_AGE_MINUTES` | float | `1440.0` | > 0 | Minimum modification age before a temp file is treated as abandoned (default 24h) |

vLLM's filesystem tier writes each block to `<hash>.bin_<random>.tmp` and then
renames it onto `<hash>.bin`; at startup it probes O_DIRECT support with
`.o_direct_probe_<random>.tmp` beside the model's `config.json`. If the engine
dies between create and rename, the temp file is orphaned on the PVC. Only
those two exact shapes are matched, so unrelated files on a shared PVC — and
`.bin` files themselves — are never selected.

Cleanup runs in the crawler, independently of the disk-usage thresholds: an
abandoned temp file is garbage whether or not the PVC is under pressure, and it
keeps its bucket directory from being reaped by the folder cleaner. Deleting a
temp file never publishes a `BlockRemoved` event, because a temp file carries no
block hash. Deletions are counted as `tmp_files_deleted` in the aggregated
status log, honour `DRY_RUN`, and are non-fatal on error: anything left behind
is retried on the next sweep.

**The age check cannot prove that a writer is dead.** It only shows that the
file has not been modified recently. A live vLLM write stalled for longer than
`TMP_FILE_MIN_AGE_MINUTES` will have its temp file removed, which makes that
store and its final rename fail. vLLM treats a failed store as a failed
offload job rather than as cache corruption, so the blast radius is one block,
but this is why the feature is off by default and why the default threshold is
24 hours. Setting `TMP_FILE_MIN_AGE_MINUTES` to 0 or less while
`ENABLE_TMP_CLEANUP=true` is rejected at startup.

`TMP_FILE_MIN_AGE_MINUTES` stands on its own and is not clamped by
`FILE_ACCESS_TIME_THRESHOLD_MINUTES`: temp-file eligibility is modification age
against the temp threshold, so with a 30-minute temp threshold a temp file last
written 40 minutes ago is removed even where cache blocks are protected for 60
minutes. A temp file has no reader whose access time would say anything.

Staleness is re-stat'ed immediately before each deletion batch, so a temp file
touched partway through a sweep is left alone. Discovery holds at most a bounded
number of candidates and sweeps as soon as that bound is reached, and the sweep
also runs whenever crawler traversal is paused on a full queue, so cleanup never
waits for a full crawl to finish. Probe files sit outside the hex-bucket space
the crawlers shard on, so exactly one crawler (the one holding hex modulo 0)
handles them, rescanning the cache root at most once a minute.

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
