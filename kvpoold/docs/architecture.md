# Architecture

## The pool and its region

`kvpoold` runs once per node. It owns the pool's records; the KV data lives in a shared region that every engine on the node maps.

- **The region** is one or more segment files in `--region-dir` (`kvpoold.mmap`, `kvpoold.mmap.1`, ...), split by vLLM's `SharedOffloadRegion`. The first GPU worker's attach creates the pool: the records, then the region, whose pages the server pre-faults so their memory is charged to its pod. The chunk size is that worker's `kv_bytes_per_chunk`, and the number of chunks is `--pool-bytes` divided by it. The server then keeps no mapping or file descriptor of the files; they keep their pages and outlive the server. Each GPU worker maps the whole region and copies its own rank's bytes of each chunk.
- **The records** are vLLM's `CPUOffloadingManager` over the region's chunks, shared by every engine, so chunk allocation, eviction and the cache policy are vLLM's. Keys are vLLM's, so engines that compute the same tokens share chunks.
- **Copies** never go through the server. A GPU worker copies between its GPU and the region with vLLM's `CPUOffloadingWorker`; the server hands out chunk ids.

A first attach that fails creates nothing, and the next one tries again. Later attaches are accepted whatever layout or model they carry: every engine on the node must match the first, and nothing checks it.

## Pins and writes

- **A pin** is one unit of a key's `ref_cnt`, held by one engine. `Lookup` pins each hit, so no other engine evicts it before this engine loads it. `PrepareLoad` hands the pin over to vLLM's `prepare_load`, so it carries the load, and `CompleteLoad` releases it. At the end of each step, `ReleaseHits` releases the step's hits that were not loaded.
- **A write** is a key with `ref_cnt` -1 that one engine fills, from `PrepareStore` until `CompleteStore`. A failed store drops its chunks.

An engine that stops cleanly sends `Leave`, which releases its pins, fails its writes and removes it from the server. An engine that dies without it keeps them until the server restarts. The server keeps no connection to a GPU worker after its attach, so it never notices that a worker died.

## Engines without the pool

A scheduler whose attach is refused or unanswered, or whose later request gets no answer or `UnknownClient`, is detached for good: every lookup misses and every store is skipped, so the engine serves without the pool. If that happens between a lookup and its load, the engine stops with an error, because vLLM cannot fail a load at that point.

A GPU worker that the server refuses, or that cannot reach the server or map its region, accepts every copy and reports it failed. A failed store drops its chunks. A failed load finishes its request with an error under vLLM's default `kv_load_failure_policy="fail"`, and is recomputed under `"recompute"`.

## Start and stop

At start, the server removes the region files in `--region-dir` and starts with no region and an empty pool. A scheduler's attach is refused until the first GPU worker has attached.

On SIGTERM or SIGINT, the server stops its loop and closes its sockets. The region's files stay until the next server removes them. Engines attached to a stopped server serve without the pool from their next request on.

## Logging

Every module logs under the `kvpoold` logger. The server configures the root logger from `--log-level`. In an engine, the adapter forwards `kvpoold` records to vLLM's `vllm` logger, so they appear in the engine's log with vLLM's format and level.
