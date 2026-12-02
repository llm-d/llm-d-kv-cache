# Deployment

`kvpoold` runs once per node, as a DaemonSet on the nodes that run engines. The engines on a node attach to that node's `kvpoold` over a Unix socket in the host's `/dev/shm`, and map the pool's region from the same directory.

## The `kvpoold` DaemonSet

- **Shared memory.** Mount the host's `/dev/shm` (a `hostPath` volume) at the same path in `kvpoold` and in every engine pod, e.g. `/host-shm`. The server sends engines the absolute paths of the region's files, and the socket is there too.
- **Memory.** `kvpoold` pre-faults the whole pool at the first worker's attach, so the pages are charged to its pod. Set its memory request and limit to `--pool-bytes` plus the process's own memory. The host's `/dev/shm` must also have room for the pool.
- **OpenShift.** Both pods need an SCC that allows `hostPath` volumes, and the same SELinux level (`seLinuxOptions.level`), so engines can open the files `kvpoold` creates.
- **Image.** `kvpoold` and the engines run the same vLLM, since both split the region into the same segment files. See [upstream-versions.md](upstream-versions.md).
- **Updates.** Use `updateStrategy: OnDelete`, and restart a node's `kvpoold` only together with its engines. A new `kvpoold` starts a new, empty pool, and the engines that were attached to the old one serve without the pool.

## `kvpoold` flags

```bash
kvpoold \
    --pool-bytes $((64 << 30)) \
    --address ipc:///host-shm/kvpoold.sock \
    --region-dir /host-shm
```

| Flag | Default | Meaning |
|---|---|---|
| `--pool-bytes` | required | Size of the pool. |
| `--address` | required | ZMQ endpoint to bind; engines set it as `kvpoold_address`. |
| `--region-dir` | required | Directory for the region's files (`kvpoold.mmap*`). The server removes them at start. |
| `--cache-policy` | `lru` | vLLM's cache policy for the pool: `lru` or `arc`. |
| `--cache-policy-module-path` | none | Module to load `--cache-policy` from when it is not built into vLLM. |
| `--log-level` | `INFO` | Level of the server's log. |

SIGTERM and SIGINT stop the server.

## Engines

The engine's image has the `kvpoold` package installed, which registers `PoolOffloadingSpec` with vLLM. Its pod mounts the host's `/dev/shm` and joins `kvpoold`'s group as above.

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

| Key | Default | Meaning |
|---|---|---|
| `kvpoold_address` | required | The server's `--address`. |
| `attach_timeout_ms` | 300000 | How long each process waits for the server to connect, and again for its attach answer, which comes after the server pre-faults the pool. |
| `call_timeout_ms` | 1000 | How long the scheduler waits for one reply. Without an answer in time, the engine serves without the pool. |

Every engine on the node runs the same model, config and layout, with the same `--prefix-caching-hash-algo` and `PYTHONHASHSEED`. Nothing checks it; see the README's Limits.
