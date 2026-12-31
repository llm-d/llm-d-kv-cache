# API, version 1

`kvpoold.api.v1` defines the messages between engine processes and the server. It does not import vLLM. `PROTOCOL_VERSION` is 1.

## Transport

Each engine process has a ZMQ DEALER connected to the server's ROUTER. A message is an empty delimiter frame and one msgpack payload; any other framing is dropped.

Both sides set ZMTP heartbeats, so a connection to a peer that stops answering is dropped even when no close arrives, as after a host crash or a network partition:

- `HEARTBEAT_IVL_MS` (2000): how often each side sends a heartbeat on an idle connection.
- `HEARTBEAT_TIMEOUT_MS` (4000): how long a side waits for an answer before it drops the connection.

The engine's DEALER uses its session id as its ZMQ routing id. An engine whose connection to the server drops detaches for good.

Every message is a tagged msgspec struct encoded as an array whose first element is the tag, the class name. Requests and replies then carry `call_id`, and every message carries its fields in the order of the tables below. A decoder ignores elements past a message's last field. The server decodes only `ToServer` and the engine only `FromServer`.

- **Requests** get exactly one reply, which repeats the request's `call_id`. The engine may have several requests outstanding, and it ignores a reply it no longer waits for: one that arrives after its deadline, or one to a call it released.
- **Notices** get no reply.
- **Server messages** are sent by the server unprompted, and get no reply: `Reclaim` and `Probe` (see "From the server").

An `OffloadKey` is vLLM's: the block hash followed by the KV cache group index, as bytes.

## Requests

| Message | Fields | Reply |
|---|---|---|
| `Attach` | `version`, `client_id` (vLLM's engine id), `rank` (the GPU worker's rank; None on the engine's request connection), `kv_bytes_per_chunk` (the bytes of one chunk for the whole engine), `session_id` (a random id per client, which is also its connection's ZMQ routing id, so the server knows the session across a reconnect) | `AttachOk(region)` |
| `Lookup` | `req_id`, `key` | `LookupOk(result)`: `miss`, `hit` or `hit_pending`. It pins nothing. |
| `CommitHits` | `req_id`, `keys` (every key the request's load will read) | `Committed(chunk_ids)` when every key is readable: each is pinned for the engine under the `CommitHits`'s `call_id`, the chunk ids are in the order of `keys`, and no access is recorded yet. `NotCommitted` when one is not, for example because it was evicted since its lookup: nothing is pinned, and the engine computes the tokens instead. |
| `PrepareStore` | `req_id`, `keys`, `positions`, `trigger` (vLLM's `StoreTrigger`: `on_compute` for computed chunks, `on_handoff` for a state block about to be reused), `drain` (the store continues a finished request's tail) | `StoreSpec(keys_to_store, chunk_ids, keys_to_retry)`: the keys to store and their chunk ids, in order, and the keys to offer again in a later step; or `NoSpace` when the pool cannot evict enough. The keys to store are reserved for the engine under the `PrepareStore`'s `call_id` until their entry in `CompleteTransfers` or a `Release` of that call, and their store completes under the `trigger` they were reserved with. A drain does not evict the request's own chunks to make room. |

`positions` gives each key's end-token position in the request, or None; vLLM's cache policies order a request's keys by it.

When the offered keys do not all fit, the pool stores the ones that do, lowest positions first, and evicts every idle chunk of every engine to make room. `keys_to_retry` is vLLM's: within a KV cache group, the offered keys from the first one that did not fit on, including keys that are already stored.

A request can instead be answered with:

- `Refused(reason)`, for a request whose handling raises. `Attach` is refused as described below.
- `UnknownClient`, for any request but `Attach` from a connection that is not an attached engine request connection: a GPU worker's connection after its `Attach`, the engine's request connection after `Leave`, or one after another connection attached with its `client_id`.
- `Draining`, for any request but `Attach` that reaches the server after it was told to stop. The server applies the notices already queued and answers the queued requests `Draining`, then exits. The engine detaches on `Draining`, whatever call id it names.

A message that does not decode is dropped, and so is a notice from a connection that is not an attached engine request connection.

## Notices

| Message | Fields | Effect |
|---|---|---|
| `CompleteTransfers` | `transfers`: `(keys, store, success, call_id)` per job, in the order the GPU workers reported them. `call_id` is the `CommitHits` a load came from, or the `PrepareStore` that reserved a store's chunks; None if the engine does not know the call. | The finished jobs. The server completes only what the named call holds, so a late completion never touches another call on the same keys. A load's pins are released, whether it succeeded or not. A store's chunks become readable on success and are dropped on failure; keys not handed to this engine under that call are ignored. |
| `PrepareLoad` | `req_id`, `keys`, `positions`, `commit_call_id` (the `CommitHits` it loads from) | vLLM's `prepare_load`: the request loads these keys from its commit. The load reads the chunk ids `Committed` returned, whose pins keep those chunks, so nothing comes back. The commit's pins on these keys pass to the load, until its entry in `CompleteTransfers`. The server records the load as a use of the keys: the cache policy's access and the peers' demand. A load naming a key more times than the commit still pins it changes nothing, and the server logs a warning. |
| `RequestFinished` | `req_id` | vLLM's `on_request_finished`: the cache policy applies the request's accesses. |
| `Release` | `call_id`: a `CommitHits`'s or a `PrepareStore`'s `call_id` | Free what the server holds for that call: a commit's pins that no `PrepareLoad` passed to a load, or the chunks a store reserved that were not copied into, whose writes fail. The engine's other calls keep theirs, even on the same keys. It may be sent before the reply arrives; a call the server holds nothing for is ignored. |
| `Leave` | | The engine is stopping and its copies have finished. Its requests finish, its pins are released, its writes fail, and the server forgets it. |

## From the server

| Message | Fields | Engine's answer |
|---|---|---|
| `Reclaim` | `call_id`: a `CommitHits`'s or a `PrepareStore`'s | Sent when the call's lease (`--lease-seconds`) ends. The engine sends `Release` for the call if it has not handed the call's chunk ids to vLLM yet, or does not know the call. If vLLM is loading from the commit or copying into the store, it sends nothing, and the transfer's entry in `CompleteTransfers` frees the chunks. What is not released is freed `--transfer-timeout-seconds` after the `Reclaim`. |
| `Probe` | | Sent to every attached request connection at each sweep, once a second at most. The engine discards it. The server detaches an engine whose connection is gone for three probes in a row. |

`Reclaim` repeats the `call_id` of an earlier request, but it is not a reply to it: the engine sets it aside, and never takes it as that request's reply.

## Attach

The pool and its region exist from the server's start, so a GPU worker or the engine's request connection may attach in any order. The server refuses:

- an `Attach` of another protocol version;
- an `Attach` whose `kv_bytes_per_chunk` differs from the region's (the server's `--kv-bytes-per-chunk`), since every engine copies with the chunk size it sends.

Every other `Attach` is answered with the region. While the server drains, `Attach` is answered `Draining` instead: the server is stopping and takes no new attachments.

`ShmFileRegion`, the region in `AttachOk`, is a msgpack map with a `type` entry holding `ShmFileRegion`, and `region_id`, `num_chunks`, `kv_bytes_per_chunk` and `segments`: one `(path, offset, length)` per segment file, in region order.

## One engine step

At start, each GPU worker sends `Attach` with its rank, maps the region from the reply and closes its connection; then the engine's request connection sends `Attach` with no rank. The engine's request connection then sends, for a request, in this order; the reply to a call that does not wait is read in a later step (see "Which calls wait"):

```
engine                                   server
  Lookup(req, key) ─────────────────────▶  pins nothing
  ◀──────────────────────────────── LookupOk(hit)
  CommitHits(req, keys to load) ────────▶  pins every key, or none
  ◀──────────────────────────────── Committed(chunk ids)
  PrepareLoad(req, keys, commit) ───────▶  records the load; no reply
  PrepareStore(req, keys) ──────────────▶  allocates, evicting if needed
  ◀──────────────────────────────── StoreSpec(keys to store, chunk ids)
  RequestFinished(req) ─────────────────▶  for each request finished since the last step
  Release(call) ────────────────────────▶  frees what a dropped commit or store holds
```

Once the GPU workers report finished copies, the engine's request connection sends them in one `CompleteTransfers`, at most one per step; a step with none sends nothing. At shutdown, after its workers have stopped, it sends `Leave`.

## Which calls wait

Each of vLLM's manager calls that reaches the server either waits for the reply or answers vLLM without it:

| vLLM call | Message | Waits for the reply |
|---|---|---|
| `lookup` | `Lookup` | No. A key the request has not looked up is sent, and answered "retry", so vLLM looks it up again in a later step; the reply answers that lookup. The answer is kept until the request finishes, so a later lookup of the key sends nothing, except `hit_pending`, which is sent again until the chunk is readable. |
| `commit_hits` | `CommitHits` | No. The commit is taken while its reply is on its way, and its keys' lookups answer `hit_pending` until its pins arrive, so vLLM holds the request and commits again in a later step; the reply answers that commit. A key the server reports as readable answers `hit` only once the request's commit has pinned it. |
| `prepare_load` | `PrepareLoad`, a notice | No reply: the chunk ids come from `Committed`, whose pins keep those chunks. |
| `prepare_store`, computed chunks: a running request's, or a finished request's tail | `PrepareStore` | No. It is answered "retry every key", so vLLM offers the keys again in a later step, and the reply answers that offer. A finished request's GPU blocks may be reused while its tail waits; vLLM then leaves those chunks out of its next offer, and they are not stored. |
| `prepare_store`, a state block about to be reused | `PrepareStore` | Yes: vLLM does not offer a state block again. |

The server reserves a store's chunks when it answers, so a reply that does not answer vLLM's next offer is given back with `Release`: when the next offer of the request is not the same keys with only later chunks added, and when the request is preempted or finishes.
