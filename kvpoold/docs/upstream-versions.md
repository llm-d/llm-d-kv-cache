# Upstream versions

kvpoold imports vLLM internals on both sides: the server uses vLLM's `CPUOffloadingManager`, cache policies and `SharedOffloadRegion`, and the adapter subclasses vLLM's `CPUOffloadingSpec`.

## vLLM

**Tested with: vLLM main at commit `2bb7eba339`** ([vllm-project/vllm#70192](https://github.com/vllm-project/vllm/pull/70192)), the commit CI installs, or an image built from that commit. It is the first commit whose offloading connector completes a step's transfers in one `on_step_end` call, which the adapter implements, so no earlier vLLM works. Other commits are untested: kvpoold uses vLLM internals (below) that vLLM changes without notice. For example, a later main moves `CPUOffloadingWorker` to another module and pins the region through a registrar that the adapter does not pass.

What kvpoold uses from vLLM:

| vLLM API | Used by | Why |
|---|---|---|
| `SharedOffloadRegion(..., mmap_path=...)`, `REGION_SEGMENTS` | server, adapter | The server creates the region's files under names it chooses, and server and engines split the region into the same segment files. |
| `CPUOffloadingManager` | server | The pool's records, chunk allocation, eviction and cache policy, which it loads by name. |
| `OffloadingManager`, `ReqContext`, `LookupResult`, `PrepareStoreOutput`, `CPULoadStoreSpec` | server, adapter | The manager interface the adapter implements and the server calls, and its types. |
| `StepEndContext`, `CompletedTransfer`, `StepResult` | adapter | `on_step_end`: the step's finished transfers, which the adapter sends to the server in one notice, and what it reports back. |
| `StoreTrigger` | server, adapter | Required by vLLM's store calls. The server passes the same one to every store. |
| `PrepareStoreOutput.keys_to_retry` | server, adapter | The keys of a store that did not fit, which the engine offers again. |
| `OffloadingManager.commit_hits` | adapter | The exact keys a load will read, which the server pins. vLLM's contract lets a commit reserve nothing, and its connector gives the manager no sign that a commit outlives its step, so kvpoold releases the commit pins that were not loaded at the end of each step. |
| `CPUOffloadingSpec`, `CPUOffloadingWorker` | adapter | The spec's chunk layout, and vLLM's own GPU worker, which copies to and from the region. |
| `CPUOffloadingInfo`, `CacheHitSource` | adapter | The CPU tier's config labels and the hit source in vLLM's metrics. |
| `OffloadingSpecFactory` | adapter | Registers `KVPooldOffloadingSpec` under its name. |
| `make_zmq_socket` | server | The server's ROUTER socket. |

Internals that vLLM does not offer as an API, and so change most easily:

| vLLM internal | Used by | Why |
|---|---|---|
| `CPUOffloadingManager.complete_load`, `.complete_store`, `.get_stats` | server | Complete the pool's loads and stores, and read its counters. They are the CPU manager's own methods, not part of the `OffloadingManager` interface, whose `on_step_end` takes a whole step's transfers. |
| `CPUOffloadingManager.allocation_sizes_in_current_batch` | server | Read by the server's `get_stats()` call after each batch of messages, since only vLLM's `get_stats()` clears it. |
| `SharedOffloadRegion._segments`, `._creator` | server, adapter | The segment files the server describes to engines, and whether a worker's mapping created new files. |
| `TieringOffloadingSpec._validate_canonical_refs` | adapter | The canonical-layout check, which `CPUOffloadingSpec` does not have. |
| `CPUOffloadingSpec` requiring `cpu_bytes_to_use` | adapter | The spec passes a one-byte placeholder; the pool's size comes from the server. |

The server and every engine on a node must run the same vLLM, since both sides depend on the same segment split and chunk layout.

Check an install:

```bash
python3 -c 'import inspect
from vllm.v1.kv_offload.cpu.shared_offload_region import REGION_SEGMENTS, SharedOffloadRegion
assert "mmap_path" in inspect.signature(SharedOffloadRegion.__init__).parameters
from vllm.v1.kv_offload.base import StepEndContext
import kvpoold.server.app, kvpoold.adapters.vllm.spec; print("ok")'
```
