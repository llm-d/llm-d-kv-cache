# Upstream versions

kvpoold imports vLLM internals on both sides: the server uses vLLM's `CPUOffloadingManager`, cache policies and `SharedOffloadRegion`, and the adapter subclasses vLLM's `CPUOffloadingSpec`.

## vLLM

**Tested with: the vLLM main commit in [`deploy/vllm.env`](../deploy/vllm.env)**, the one file that names it. CI installs it, the server's image is built from it, and the engine in `deploy/engine-example.yaml` installs its wheel. No release has it; vLLM publishes a wheel for every main commit at `https://wheels.vllm.ai/<commit>`. Other commits are untested: kvpoold uses vLLM internals (below) that vLLM changes without notice.

To move to another commit, set `VLLM_COMMIT` and `VLLM_WHEEL` in `deploy/vllm.env`. The wheel's file name changes with every commit: take it from `https://wheels.vllm.ai/<commit>/vllm/`. The engine installs that wheel and its requirements over `vllm/vllm-openai:v0.35.0`, keeping the image's torch, so check the new commit still requires that release's torch (`requirements/cuda.txt` at the commit).

What kvpoold uses from vLLM:

| vLLM API | Used by | Why |
|---|---|---|
| `SharedOffloadRegion(..., mmap_path=..., registrar=...)`, `REGION_SEGMENTS` | server, adapter | The server creates the region's files under names it chooses, and server and engines split the region into the same segment files. A GPU worker passes its device runtime as the `registrar`, which pins the mapping for the GPU's copies. The snapshot records the segment count and is refused by a vLLM that splits the region differently. |
| `vllm.__version__` | server | The snapshot records it and is refused by another vLLM, whose manager internals and segment split may differ. |
| `CPUOffloadingManager` | server | The pool's records, chunk allocation, eviction and cache policy, which it loads by name. |
| `OffloadingManager`, `ReqContext`, `LookupResult`, `PrepareStoreOutput`, `CPULoadStoreSpec` | server, adapter | The manager interface the adapter implements and the server calls, and its types. vLLM makes a `ReqContext` for each call, so the server makes one for each manager call too, from the positions the client sent for the request. |
| `StepEndContext`, `CompletedTransfer`, `StepResult` | adapter | `on_step_end`: the step's finished transfers, which the adapter sends to the server in one notice, and what it reports back. |
| `StoreTrigger` | server, adapter | Required by vLLM's store calls. The adapter names the engine's own trigger on the wire, and the server keeps it with each write so the store completes under it. vLLM requires one on every completion too, where it does not read it; the server passes `ON_COMPUTE`. |
| `prepare_store(..., drain=...)` | server, adapter | Whether the store continues a finished request's tail. The adapter sends it, and the server passes it to the manager, which then does not evict the request's own chunks for it. |
| `PrepareStoreOutput.keys_to_retry` | server, adapter | The keys of a store that did not fit, which the engine offers again. |
| `get_offload_group_idx` | adapter | Each key's KV cache group, which the adapter passes to the client with the keys to store; the client compares them and never parses a key. |
| `OffloadingManager.commit_hits`, `LookupResult.HIT_PENDING` | adapter | The exact keys a load will read, which the server pins. vLLM takes a commit whose keys are not all readable yet, and holds the request until they are: kvpoold answers `HIT_PENDING` for a key until the request's commit has pinned it, so its commit does not wait for the server. The server pins only readable chunks, so a commit that names a chunk still being written is not committed, and vLLM computes those tokens. |
| `CPUOffloadingSpec` (`supports_canonical_layout`), `CPUOffloadingWorker` (`vllm.v1.kv_offload.cpu.worker`) | adapter | The spec's chunk layout, and vLLM's own GPU worker, which copies to and from the region. |
| `OffloadingWorker.make_compute_wait` | adapter | The worker of a process that serves without the pool implements it; it copies nothing, so there is nothing to wait for. |
| `CPUOffloadingInfo`, `CacheHitSource` | adapter | The CPU tier's config labels and the hit source in vLLM's metrics. |
| `OffloadingSpecFactory` | adapter | Registers `KVPooldOffloadingSpec` under its name. |
| `make_zmq_socket` | server | The server's ROUTER socket. |

Internals that vLLM does not offer as an API, and so change most easily:

| vLLM internal | Used by | Why |
|---|---|---|
| `CPUOffloadingManager.complete_load`, `.complete_store`, `.get_stats` | server | Complete the pool's loads and stores, and read its counters. They are the CPU manager's own methods, not part of the `OffloadingManager` interface, whose `on_step_end` takes a whole step's transfers. |
| `CPUOffloadingManager.allocation_sizes_in_current_batch` | server | Read by the server's `get_stats()` call after each batch of messages, since only vLLM's `get_stats()` clears it. |
| `CPUOffloadingManager._num_allocated_chunks`, `._free_list`, `._num_evictable_cache_chunks`, `._num_write_pending_chunks`, `._policy` | server | The snapshot: `to_snapshot` reads these counters and the policy, and `from_snapshot` sets them for the chunks and records it puts back. |
| `SharedOffloadRegion._segments`, `._creator` | server, adapter | The segment files the server describes to engines, and whether a worker's mapping created new files. |
| `ReqContext(_offload_key_positions=...)` | server | The request's key positions, for the cache policy's ordering. The field is private, and the server sets it when it makes each call's context. |
| `TieringOffloadingSpec._validate_canonical_refs` | adapter | The canonical-layout check, which `CPUOffloadingSpec` does not have. |
| `LRUCachePolicy.chunks`, `._ranks` | server | The snapshot: the resident keys sorted by `(rank, key)` are the policy's eviction order, and `from_snapshot` inserts them in that order through `insert`, so the order alone carries LRU's state. |
| `ARCCachePolicy.t1`, `.t2`, `.b1`, `.b2`, `.target_t1_size` | server | The snapshot: `to_snapshot` reads these structures and `from_snapshot` sets them directly, each as an `OrderedDict` (vLLM's ARC moves keys to the end and pops the oldest ghost with `popitem(last=False)`), since ARC has no method to add a chunk to T2 or a ghost list. T2 is rebuilt from the chunks not in T1. Its `_running` and `_running_by_request` are per-request and are not saved. |
| `ChunkStatus.chunk_id`, `.ref_cnt`, `.ready_time`, `.last_demand_time` | server | A restored chunk is built with `ChunkStatus(chunk_id)`; a readable one gets its pin count in `ref_cnt`, and both times set to `monotonic()`, since the chunk became readable at the restore. A chunk being written keeps the constructor's `ref_cnt` -1. |
| `CPUOffloadingSpec` requiring `cpu_bytes_to_use` | adapter | The spec passes a one-byte placeholder; the pool's size comes from the server. |

The server and every engine on a node must run the same vLLM, since both sides depend on the same segment split and chunk layout.

Check an install:

```bash
python3 -c 'import inspect
from vllm.v1.kv_offload.cpu.shared_offload_region import REGION_SEGMENTS, SharedOffloadRegion
assert {"mmap_path", "registrar"} <= set(inspect.signature(SharedOffloadRegion.__init__).parameters)
from vllm.v1.kv_offload.base import OffloadingManager
assert "drain" in inspect.signature(OffloadingManager.prepare_store).parameters
import kvpoold.server.app, kvpoold.adapters.vllm.spec; print("ok")'
```
