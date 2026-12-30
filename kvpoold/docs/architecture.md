# Architecture

## The pool and its region

`kvpoold` runs once per node. It owns the pool's records; the KV data lives in a shared region that every engine on the node maps.

- **The region** is one or more segment files in `--region-dir` (`kvpoold.mmap`, `kvpoold.mmap.1`, ...), split by vLLM's `SharedOffloadRegion`. The server creates the pool at start: the records, then the region, whose pages it pre-faults so their memory is charged to its pod. The chunk size is `--kv-bytes-per-chunk`, and the number of chunks is `--pool-bytes` divided by it. Every attach must send that chunk size, since each engine copies with the size it sends. The server then keeps no mapping or file descriptor of the files; they keep their pages and outlive the server. Each GPU worker maps the whole region and copies its own rank's bytes of each chunk.
- **The records** are vLLM's `CPUOffloadingManager` over the region's chunks, shared by every engine, so chunk allocation, eviction and the cache policy are vLLM's. Keys are vLLM's, so engines that compute the same tokens share chunks.
- **Copies** never go through the server. A GPU worker copies between its GPU and the region with vLLM's `CPUOffloadingWorker`; the server hands out chunk ids.

Attaches with the pool's chunk size are accepted whatever layout or model they carry: every engine on the node must run the same model and config, and nothing checks it.

## Pins and writes

- **A pin** is one unit of a key's `ref_cnt`, held by one engine. `Lookup` pins nothing. `CommitHits` pins every key a request will load, or none if one is no longer readable, so no other engine evicts them before this engine loads them. The commit is vLLM's `prepare_load`, so it is also where the chunk ids come from: they are in the reply to `CommitHits`, and the pins keep the chunks at those ids. The server records a commit's pins under the `call_id` of its `CommitHits`. The request's `PrepareLoad` names that commit: the pins on the keys it loads pass to the load, and it records the load as a use of the keys. The load's entry in `CompleteTransfers` releases those pins. `Release` with the commit's `call_id` frees the pins no load took: at the end of the step that loaded from it, for the keys vLLM cut from the hit after the commit, and when the request commits to other keys or none, or is preempted or finishes. A commit that is pinned and not loaded yet is kept across steps while vLLM keeps the request's plan live: `on_schedule_end` is told which requests those are, and releases the commits of the rest. A request whose load vLLM accepted but deferred is live, so its commit waits for its keys to be readable; a request vLLM no longer names will not load, and its pins would keep the chunks unevictable for every engine on the node. The engine sends `CommitHits` without waiting (see "Which calls wait" in [api.md](api.md)), so it may drop a commit before the reply arrives; `Release` names the commit by its `call_id`, so it releases it all the same.
- **A write** is a key with `ref_cnt` -1 that one engine fills. `PrepareStore` reserves it, and its entry in `CompleteTransfers` ends it: a successful store makes the chunk readable, and a failed one drops it. A `Release` of the `PrepareStore` that reserved it ends it too, and drops it. The engine says why it stores the keys when it reserves them, and the server keeps that `trigger` with the write, so the store completes under it: computed chunks store `on_compute`, and a state block about to be reused stores `on_handoff`.

A store that does not fit is stored in part, as vLLM's manager does: the lowest positions that fit are stored, every idle chunk in the pool is evicted to make room for them, whichever engine stored it, and the rest come back as `keys_to_retry` for the engine to offer in a later step. Pinned chunks and writes are never evicted.

A reserved write can go unused. The engine sends the `PrepareStore` of computed chunks without waiting for the reply, and uses the reply only when vLLM offers the same keys again in a later step (see "Which calls wait" in [api.md](api.md)). When vLLM offers other keys instead, or the request is preempted or finishes first, the engine never copies into the reserved chunks, so it gives them back with `Release`. The server records each write under the `call_id` of the `PrepareStore` that reserved it, and `Release` names that `call_id`, so the server fails only that store's writes and their chunks are free again. Naming the keys instead could fail a write of the same key that another of the engine's stores is still copying into.

An engine that stops cleanly sends `Leave`, which releases its pins, fails its writes and removes it from the server. Nothing else is held for good either. Each commit and each store's reservation has a lease (`--lease-seconds`); when it ends, the server sends the engine `Reclaim` with the call's `call_id`. The engine answers with `Release` if it has not handed the call's chunk ids to vLLM yet, or does not know the call; if vLLM is loading from the commit or copying into the store, it sends nothing, and the transfer's completion frees the chunks. A reclaimed commit's next `commit_hits` returns False, so vLLM computes those tokens instead. A record that is reclaimed and not released is freed `--transfer-timeout-seconds` after its `Reclaim`, and a load that never completes is freed the same time after its `PrepareLoad`, since a copy may still be reading or writing its chunks until then. The server also sends every attached request connection a `Probe` at each sweep, once a second at most. An engine whose connection is gone for three probes in a row is detached: its requests finish, and its commits and stores are freed `--transfer-timeout-seconds` later. The server keeps no connection to a GPU worker after its attach, so it notices a dead engine only through its request connection.

## Engines without the pool

An engine detaches from the pool for good when:

- its attach is refused or gets no answer;
- a later request gets no answer, or gets `UnknownClient`;
- its connection to the server drops. That happens when the server closes its socket or exits, or when the heartbeat finds that the server hangs.

A detached engine serves without the pool: every lookup misses, every commit is refused, and every store is skipped.

The engine notices a dropped connection at its next call to the client, and it does not wait for a timeout. A request that waits on a reply from the server stays in vLLM's waiting queue, and vLLM checks each waiting request again in every step. So while any request waits, the client is called in every step, and it detaches within one step of the drop. A blocking call stops waiting as soon as the connection drops.

Before it detaches, a store that got no reply releases its call, because the server may have reserved chunks for it. At shutdown, a detached engine still sends `Leave`, which releases anything a timed-out request took on the server.

A detach can come between a commit and its load. The server may have released the chunks by then, so the manager returns a `DetachedLoadSpec` instead of the chunk ids, and each worker's `KVPooldWorker` reports the load as failed without copying. vLLM then applies its `kv_load_failure_policy`:

- `recompute` computes the tokens again. Use this setting.
- `fail`, the default, ends the request with an error.

A sync load runs within the step that schedules the request, and cannot fail. A detach before a sync load stops the engine with an error.

A detach before the commit only makes the commit fail, and vLLM computes the tokens instead.

A GPU worker that the server refuses, or that cannot reach the server or map its region, never reports ready. `KVPooldOffloadingSpec` sets vLLM's `async_init`, under which the engine serves without offloading until every worker reports ready, so an engine with such a worker never looks up, loads or stores, even if its scheduler attached. Every other worker is ready once it is built, so an engine whose workers all mapped the region starts offloading after its first step.

## Start and stop

The pool's contents survive a planned restart. A clean stop saves the pool's records in a snapshot file beside the region's files; the next start restores them and keeps the region.

**A clean stop** is SIGTERM or SIGINT: the server stops its loop, drains (see "Pins and writes"), and writes `kvpoold.snapshot` in `--region-dir`. The snapshot is the records: each chunk the cache policy holds, with its chunk id and its `ref_cnt` (-1 while being written, else its pin count over every commit and load), in the policy's eviction order; for ARC, its T1 keys and ghost lists as well. It also names the region's files by device and inode, as recorded when this instance created or restored them, so an instance that replaced the files under the same names before the save leaves a snapshot that does not describe them. It holds what is held, not who holds it: deadlines, engine ids, call ids and request positions describe connections that ended with the old server. The snapshot is written to a temporary file and renamed into place, so an interrupted write leaves the previous snapshot or none. The next start removes a temporary file that an interrupted write left.

**The next start** reads the snapshot and removes its file at once, so the records of an instance that later crashes are never loaded. The snapshot is usable when it is of this pool: the same `--pool-bytes`, `--kv-bytes-per-chunk` and `--cache-policy`, the region's first segment is `<region-dir>/kvpoold.mmap`, and every segment file is the file the snapshot names, with its length. Only LRU and ARC are snapshotted; a pool with a cache policy from `--cache-policy-module-path` saves no snapshot and takes none, and starts empty.

- **Usable**: the region's files are kept, with the bytes they hold, and the records are restored into the pool, after checking the chunk ids and that the snapshot is of this pool's policy. The restored chunks are hits at once. The restored pins and writes have no owner, so no engine can release or complete them: the server holds them as one departed engine's records (one load per pin layer, one store for all the writes) and frees them `--transfer-timeout-seconds` after the start. Only the chunks being copied at the stop are held that long.
- **Otherwise**: the server removes the region's files and creates a new region, as when no snapshot exists. A crash, a snapshot that cannot be read or does not decode, one of another pool or of bad chunk ids, files another instance created under the region's names, or a truncated region file lands here, and the server logs which. The pool starts empty.

The new region's files are new inodes, so an old GPU worker's late copy into the unlinked pages of the old one cannot reach the new region's data. An engine that was running at the restart detached when the server closed its socket, and serves without the pool until it restarts; a new engine attaches as usual and finds the restored chunks. Late notices from an old engine's connection reach the new server under a routing id it does not know, and are dropped.

The records are built first, so a cache policy that cannot start fails before any file is touched. A chunk size that is not a positive multiple of the page size, a pool smaller than one chunk, or a region that does not fit in `--region-dir` fails the start. The server binds its socket only after the pool exists, so an engine can attach only to a pool that is ready. Engines attached to a stopped server serve without the pool from their next request on.

## Logging

Every module logs under the `kvpoold` logger. The server configures the root logger from `--log-level`. In an engine, the adapter forwards `kvpoold` records to vLLM's `vllm` logger, so they appear in the engine's log with vLLM's format and level.
