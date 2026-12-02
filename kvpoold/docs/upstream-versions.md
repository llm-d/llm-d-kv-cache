# Upstream versions

kvpoold imports vLLM internals on both sides: the server uses vLLM's `CPUOffloadingManager`, cache policies and `SharedOffloadRegion`, and the adapter subclasses vLLM's `CPUOffloadingSpec`.

## vLLM

**Tested with: vLLM main at commit `b93d6e4c17`** ([vllm-project/vllm#67258](https://github.com/vllm-project/vllm/pull/67258)), the commit CI installs, or an image built from that commit. It is the first commit with `SharedOffloadRegion`'s `mmap_path`, so no earlier vLLM works. Other commits are untested: kvpoold uses vLLM internals (below) that vLLM changes without notice. For example, a later main lets `prepare_store` store part of a request's chunks and return the rest in `keys_to_retry`, which kvpoold does not pass on to the engine.

What kvpoold uses from vLLM:

| vLLM API | Used by | Why |
|---|---|---|
| `SharedOffloadRegion(..., mmap_path=...)`, `REGION_SEGMENTS` | server, adapter | The server creates the region's files under names it chooses, and server and engines split the region into the same segment files. |
| `CPUOffloadingManager`, `CachePolicyFactory` | server | The pool's records, chunk allocation, eviction and cache policy. |
| `OffloadingManager`, `ReqContext`, `LookupResult`, `PrepareStoreOutput`, `CPULoadStoreSpec` | server, adapter | The manager interface the adapter implements and the server calls, and its types. |
| `StoreTrigger` (optional) | server | Passed to the store calls of a vLLM that has it; a vLLM without it is also supported. |
| `CPUOffloadingSpec`, `CPUOffloadingWorker` | adapter | The spec's chunk layout, and vLLM's own GPU worker, which copies to and from the region. |
| `CPUOffloadingInfo`, `CacheHitSource` | adapter | The CPU tier's config labels and the hit source in vLLM's metrics. |
| `OffloadingSpecFactory` | adapter | Registers `PoolOffloadingSpec` under its name. |
| `make_zmq_socket` | server | The server's ROUTER socket. |

Internals that vLLM does not offer as an API, and so change most easily:

| vLLM internal | Used by | Why |
|---|---|---|
| `CPUOffloadingManager._prepare_load(..., record_access=False)` | server | Pins a lookup hit without recording an access. |
| `CPUOffloadingManager.allocation_sizes_in_current_batch` | server | Cleared after each store, since only vLLM's `get_stats()` clears it and the server never calls it. |
| `SharedOffloadRegion._segments`, `._creator` | server, adapter | The segment files the server describes to engines, and whether a worker's mapping created new files. |
| `TieringOffloadingSpec._validate_canonical_refs` | adapter | The canonical-layout check, which `CPUOffloadingSpec` does not have. |
| `CPUOffloadingSpec` requiring `cpu_bytes_to_use` | adapter | The spec passes a one-byte placeholder; the pool's size comes from the server. |

The server and every engine on a node must run the same vLLM, since both sides depend on the same segment split and chunk layout.

Check an install:

```bash
python3 -c 'import inspect
from vllm.v1.kv_offload.cpu.shared_offload_region import REGION_SEGMENTS, SharedOffloadRegion
assert "mmap_path" in inspect.signature(SharedOffloadRegion.__init__).parameters
import kvpoold.server.app, kvpoold.adapters.vllm.spec; print("ok")'
```
