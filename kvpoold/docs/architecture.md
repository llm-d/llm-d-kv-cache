# Architecture

## The pool and its region

`kvpoold` runs once per node. It owns the pool's records; the KV data lives in a shared region that every engine on the node maps.

- **The region** is a set of segment files in the host's `/dev/shm` (`kvpoold.mmap`, `kvpoold.mmap.1`, ...), cut by vLLM's own `SharedOffloadRegion` split. The first GPU worker's attach creates them and pre-faults every page, so the memory is allocated in RAM and charged to the server's process. The chunk size is that worker's `kv_bytes_per_chunk`, the bytes of one chunk across every rank of its engine, and the number of chunks is `--pool-bytes` divided by it. The server keeps neither a mapping nor a file descriptor of the files: they keep their pages with no process mapping them, and they outlive the server. The attach reply describes them as a `ShmFileRegion`; each GPU worker maps its own rank's part.
- **The records** are vLLM's own `CPUOffloadingManager` over the region's chunks, shared by every engine, so chunk allocation, eviction and the cache policy are vLLM's. The pool uses vLLM's keys as they are, so every engine's key for the same tokens is the same key. The server adds who holds what (below).
- **Copies** never go through the server. A GPU worker copies KV data between its GPU and the region with vLLM's stock `CPUOffloadingWorker`. The server only hands out chunk ids.

The server does not compare an engine's layout, model or block hashing with the pool's: a later attach is accepted whatever it carries. Every engine on the node must match the first (see the README's Limits).

## Who holds what: pins and writes

- **A pin** is one unit of a key's `ref_cnt`, held by one engine. `Lookup` pins each hit, so no other engine evicts it before this engine loads it. `PrepareLoad` hands the pin over to vLLM's own `prepare_load`, so it carries the load, and `CompleteLoad` releases it through vLLM's `complete_load`. At the end of each step, the engine's `ReleaseHits` releases the step's hits that it did not load.
- **A write** is a key with `ref_cnt` -1 that one engine fills, from `PrepareStore` until `CompleteStore`. Only the engine that was handed a key completes it. A failed store drops its chunks.

A pin or write lasts until the engine releases it. An engine that stops cleanly sends `Leave`, which releases its pins, fails its writes and removes the engine from the server. The server needs no connection to a GPU worker after its attach, so it never notices that a worker died.

## Detached engines

A scheduler whose server does not answer, or answers `UnknownClient` (as after `Leave`), is detached for good: every lookup misses and every store is skipped, so the engine serves without the pool rather than wait. The step's unloaded hits are still released at its end.

A GPU worker that the server refuses, or that cannot reach the server or map its region, serves without the pool: it accepts every copy and reports it failed, and the engine recomputes.

## Start and stop

At start, the server removes every region file in `--region-dir` and starts with no region and an empty pool. The first GPU worker's attach creates the region. A scheduler's attach is refused until a worker of the pool has attached.

On SIGTERM or SIGINT, the server stops its loop and closes its sockets. The region's files stay in `--region-dir`; the next server removes them. An engine that holds a stopped server's region keeps its mapping, and its scheduler is detached once it finds that the new server does not know it.

## Logging

Every module logs under the `kvpoold` logger. In an engine, the vLLM adapter forwards those records to vLLM's `vllm` logger, so they appear in the engine's log with vLLM's format and level. The server configures the root logger from `--log-level`.
