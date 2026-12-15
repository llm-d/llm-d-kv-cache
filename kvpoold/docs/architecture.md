# Architecture

## The pool and its region

`kvpoold` runs once per node. It owns the pool's records; the KV data lives in a shared region that every engine on the node maps.

- **The region** is one or more segment files in `--region-dir` (`kvpoold.mmap`, `kvpoold.mmap.1`, ...), split by vLLM's `SharedOffloadRegion`. The server creates the pool at start: the records, then the region, whose pages it pre-faults so their memory is charged to its pod. The chunk size is `--kv-bytes-per-chunk`, and the number of chunks is `--pool-bytes` divided by it. Every attach must send that chunk size, since each engine copies with the size it sends. The server then keeps no mapping or file descriptor of the files; they keep their pages and outlive the server. Each GPU worker maps the whole region and copies its own rank's bytes of each chunk.
- **The records** are vLLM's `CPUOffloadingManager` over the region's chunks, shared by every engine, so chunk allocation, eviction and the cache policy are vLLM's. Keys are vLLM's, so engines that compute the same tokens share chunks.
- **Copies** never go through the server. A GPU worker copies between its GPU and the region with vLLM's `CPUOffloadingWorker`; the server hands out chunk ids.

Attaches with the pool's chunk size are accepted whatever layout or model they carry: every engine on the node must run the same model and config, and nothing checks it.

## Pins and writes

- **A pin** is one unit of a key's `ref_cnt`, held by one engine. `Lookup` pins nothing. `CommitHits` pins every key a request will load, or none if one is no longer readable, so no other engine evicts them before this engine loads them. The commit is vLLM's `prepare_load`, so it is also where the chunk ids come from: they are in the reply to `CommitHits`, and the pins keep the chunks at those ids. The request's `PrepareLoad` is a notice that records the load as a use of the keys. The load's entry in `CompleteTransfers` releases the pin. At the end of each step, `ReleaseHits` releases the committed keys that were not loaded: those vLLM cut from the hit after the commit, and those of requests that got no device blocks. A request that commits again, or drops its commit, releases its earlier commit at once.
- **A write** is a key with `ref_cnt` -1 that one engine fills, from `PrepareStore` until its entry in `CompleteTransfers`. A failed store drops its chunks.

A store that does not fit is stored in part, as vLLM's manager does: the lowest positions that fit are stored, every idle chunk in the pool is evicted to make room for them, whichever engine stored it, and the rest come back as `keys_to_retry` for the engine to offer in a later step. Pinned chunks and writes are never evicted.

An engine that stops cleanly sends `Leave`, which releases its pins, fails its writes and removes it from the server. An engine that dies without it keeps them until the server restarts. The server keeps no connection to a GPU worker after its attach, so it never notices that a worker died.

## Engines without the pool

An engine whose request connection is refused or unanswered at attach, or whose later request gets no answer or `UnknownClient`, is detached for good: every lookup misses and every store is skipped, so the engine serves without the pool. It still sends `Leave` at shutdown, which releases what a request that timed out took on the server anyway. If it is detached between a commit and its load, the engine stops with an error, because vLLM cannot fail a load at that point; a detach before the commit only makes the commit fail, and vLLM computes the tokens instead.

A GPU worker that the server refuses, or that cannot reach the server or map its region, accepts every copy and reports it failed. A failed store drops its chunks. A failed load finishes its request with an error under vLLM's default `kv_load_failure_policy="fail"`, and is recomputed under `"recompute"`.

## Start and stop

At start, the server removes the region files in `--region-dir`, creates the pool's records and a new region, and pre-faults every page. It binds its socket only then, so an engine can attach only to a pool that exists. A cache policy that cannot start, a chunk size that is not a positive multiple of the page size, a pool smaller than one chunk, or a region that does not fit in `--region-dir` fails the start. The pool starts empty.

On SIGTERM or SIGINT, the server stops its loop and closes its sockets. The region's files stay until the next server removes them. Engines attached to a stopped server serve without the pool from their next request on.

## Logging

Every module logs under the `kvpoold` logger. The server configures the root logger from `--log-level`. In an engine, the adapter forwards `kvpoold` records to vLLM's `vllm` logger, so they appear in the engine's log with vLLM's format and level.
