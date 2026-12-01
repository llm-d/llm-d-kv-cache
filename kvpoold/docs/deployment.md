# Deployment

The server and every engine on the node mount the host's `/dev/shm` at the same path, e.g. `/host-shm`, so the paths in the server's `ShmFileRegion` are the ones the engines open. The region's files are mode 0660, so engines running as another user open them through a group they share with the server.

## Running `kvpoold`

```bash
kvpoold \
    --pool-bytes $((64 << 30)) \
    --address ipc:///host-shm/kvpoold.sock \
    --region-dir /host-shm \
    --cache-policy lru
```

| Flag | Default | Meaning |
|---|---|---|
| `--pool-bytes` | required | Size of the pool. Its memory is allocated in RAM at the first worker's attach and charged to the server's process, so a memory limit on the server must stay above it. |
| `--address` | required | ZMQ endpoint to bind; engines set it as `kvpoold_address`. |
| `--region-dir` | required | Directory for the region's files (`kvpoold.mmap*`). The server removes the files of that name at start. |
| `--cache-policy` | `lru` | vLLM's cache policy for the pool, by name: `lru` or `arc`. |
| `--cache-policy-module-path` | none | Module to load `--cache-policy` from when it is not built into vLLM. |
| `--log-level` | `INFO` | Level of the server's log. |

SIGTERM and SIGINT stop the server. The region's files stay until the next server starts and removes them. The engines of the node must be restarted with a new server.

## Configuring an engine

```bash
vllm serve <model> --kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "PoolOffloadingSpec",
    "canonical_layout": true,
    "kvpoold_address": "ipc:///host-shm/kvpoold.sock"
  }}'
```

`spec_name` resolves through the package's `vllm.general_plugins` entry point. Without the package installed as a distribution, set `"spec_module_path": "kvpoold.adapters.vllm.spec"` as well.

| Key | Default | Meaning |
|---|---|---|
| `kvpoold_address` | required | The server's `--address`. |
| `attach_timeout_ms` | 300000 | How long a process waits for a server to connect, and again for its attach answer. It bounds both waiting for a server that is not running and waiting while the server creates and pre-faults the pool. |
| `call_timeout_ms` | 1000 | How long the scheduler waits for one lookup or prepare reply. A server that does not answer in time is treated as gone for the rest of the engine's life. |

Every engine on the node must run the same model, the same config and the same layout, with the same `--prefix-caching-hash-algo` and the same `PYTHONHASHSEED` (set in all of them, or in none). Nothing checks it; see the README's Limits.
