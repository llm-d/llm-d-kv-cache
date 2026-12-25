# Deployment

`kvpoold` runs once per node, as a DaemonSet on the nodes that run engines. The engines on a node attach to that node's `kvpoold` over a Unix socket in the host's `/dev/shm`, and map the pool's region from the same directory.

## The `kvpoold` DaemonSet

- **Shared memory.** Mount the host's `/dev/shm` (a `hostPath` volume) at the same path in `kvpoold` and in every engine pod, e.g. `/host-shm`. The server sends engines the absolute paths of the region's files, and the socket is there too.
- **Memory.** `kvpoold` pre-faults the whole pool at start, before it binds its socket, so the pages are charged to its pod and a pool that does not fit fails its start. Set its memory to `--pool-bytes` plus the process's own memory, with requests equal to limits for CPU and memory, so the pod is not among the first evicted under memory pressure: evicting `kvpoold` loses the pool and frees none of its memory, which stays in the host's `/dev/shm`. The host's `/dev/shm` must also have room for the pool.
- **Permissions.** The region's files (`0660`) and the socket (`0770`) belong to `kvpoold`'s group, its `runAsGroup`, and are open to that group only. Every engine pod `kvpoold` serves must have the same gid, as its `runAsGroup` or in its `supplementalGroups`; an engine outside the group cannot connect, and serves without the pool. The image's default group is 0, which OpenShift gives every pod. Its entrypoint sets the umask `0007` that gives the socket its group access; keep it if you replace the entrypoint.
- **Nodes.** Run `kvpoold` only on the engines' nodes, with a `nodeSelector` for them and tolerations for their taints.
- **SELinux.** On SELinux nodes, as on OpenShift, run `kvpoold` and the engine pods with `seLinuxOptions.type: spc_t`. A container's default type, `container_t`, cannot create or open files in the host's `/dev/shm`, which is `tmpfs_t`. On OpenShift, the pods' service account needs an SCC that allows `hostPath` volumes and that type, e.g. `privileged`.
- **Image.** `kvpoold` and the engines run the same vLLM, since both split the region into the same segment files. See [upstream-versions.md](upstream-versions.md).
- **Updates.** Use `updateStrategy: OnDelete`, and restart a node's `kvpoold` only together with its engines. A new `kvpoold` starts a new, empty pool, and the engines that were attached to the old one serve without the pool.

## `kvpoold` flags

```bash
kvpoold \
    --pool-bytes $((64 << 30)) \
    --kv-bytes-per-chunk <engines' chunk size> \
    --address ipc:///host-shm/kvpoold.sock \
    --region-dir /host-shm
```

| Flag | Default | Meaning |
|---|---|---|
| `--pool-bytes` | required | Size of the pool. It holds `--pool-bytes` divided by `--kv-bytes-per-chunk` chunks. |
| `--kv-bytes-per-chunk` | required | Size of one chunk: the engines' chunk size (see below). A multiple of the page size. |
| `--address` | required | ZMQ endpoint to bind; engines set it as `kvpoold_address`. |
| `--region-dir` | required | Directory for the region's files (`kvpoold.mmap*`). The server removes them at start. |
| `--cache-policy` | `lru` | vLLM's cache policy for the pool: `lru` or `arc`. |
| `--cache-policy-module-path` | none | Module to load `--cache-policy` from when it is not built into vLLM. |
| `--log-level` | `INFO` | Level of the server's log. |

SIGTERM and SIGINT stop the server.

### The chunk size

`--kv-bytes-per-chunk` is the chunk size every engine on the node attaches with, vLLM's `kv_bytes_per_chunk` for the CPU tier. It follows from the engine's model, KV cache dtype, block size, `blocks_per_chunk` and parallel layout, so every engine on the node has the same one when they all run the same model and config. An engine that attaches with another size is refused and serves without the pool, and its log names both sizes:

```
the pool server refused the attach: a chunk of 2097152 bytes; the pool's chunks are 1048576 bytes (kvpoold's --kv-bytes-per-chunk)
```

To find the size, start one engine against `kvpoold` and set `--kv-bytes-per-chunk` to the size its log names.

## Engines

The engine's image has the `kvpoold` package installed, which registers `KVPooldOffloadingSpec` with vLLM. Its pod mounts the host's `/dev/shm` and has `kvpoold`'s gid (see Permissions).

```bash
vllm serve <model> --kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "KVPooldOffloadingSpec",
    "canonical_layout": true,
    "kvpoold_address": "ipc:///host-shm/kvpoold.sock"
  },
  "kv_load_failure_policy": "recompute"}'
```

| Key | Default | Meaning |
|---|---|---|
| `kvpoold_address` | required | The server's `--address`. |
| `attach_timeout_ms` | 300000 | How long each process waits for the server to connect, and again for its attach answer. The server binds its socket once it has pre-faulted the pool, so an engine that starts with it waits out the pre-fault. |
| `call_timeout_ms` | 1000 | How long the engine's request connection waits for one reply. Without an answer in time, the engine serves without the pool. |

Set vLLM's `kv_load_failure_policy` to `recompute`, as above: a load that the engine committed to before it detached from the server fails, and `recompute` computes its tokens instead of ending the request with an error.

Every engine on the node runs the same model, config and layout, with the same `--prefix-caching-hash-algo` and `PYTHONHASHSEED`. Nothing checks it; see the README's Limits.
