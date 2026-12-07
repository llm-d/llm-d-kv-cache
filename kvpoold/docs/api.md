# API, version 1

`kvpoold.api.v1` defines the messages between engine processes and the server. It does not import vLLM. `PROTOCOL_VERSION` is 1.

## Transport

Each engine process has a ZMQ DEALER connected to the server's ROUTER. A message is an empty delimiter frame and one msgpack payload; any other framing is dropped.

Every message is a tagged msgspec struct encoded as an array whose first element is the tag, the class name. Requests and replies then carry `call_id`, and every message carries its fields in the order of the tables below. A decoder ignores elements past a message's last field. The server decodes only `ToServer` and the engine only `FromServer`.

- **Requests** get exactly one reply, which repeats the request's `call_id`. The client keeps one request outstanding and drops a reply with another `call_id`, such as a late one.
- **Notices** get no reply.

An `OffloadKey` is vLLM's: the block hash followed by the KV cache group index, as bytes.

## Requests

| Message | Fields | Reply |
|---|---|---|
| `Attach` | `version`, `client_id` (vLLM's engine id), `rank` (the GPU worker's rank; None for the scheduler), `kv_bytes_per_chunk` (the bytes of one chunk for the whole engine) | `AttachOk(region)` |
| `Lookup` | `req_id`, `key` | `LookupOk(result)`: `miss`, `hit` or `hit_pending`. It pins nothing. |
| `CommitHits` | `req_id`, `keys` (every key the request's load will read) | `Committed` when every key is readable: each is pinned for the engine, and no access is recorded yet. `NotCommitted` when one is not, for example because it was evicted since its lookup: nothing is pinned, and the engine computes the tokens instead. |
| `PrepareLoad` | `req_id`, `keys`, `positions` | `LoadSpec(chunk_ids)`, in order; the ids are the ones `CommitHits` resolved, since its pins kept those chunks. |
| `PrepareStore` | `req_id`, `keys`, `positions` | `StoreSpec(keys_to_store, chunk_ids, keys_to_retry)`: the keys to store and their chunk ids, in order, and the keys to offer again in a later step; or `NoSpace` when the pool cannot evict enough. |

`positions` gives each key's end-token position in the request, or None; vLLM's cache policies order a request's keys by it.

When the offered keys do not all fit, the pool stores the ones that do, lowest positions first, and evicts every idle chunk of every engine to make room. `keys_to_retry` is vLLM's: within a KV cache group, the offered keys from the first one that did not fit on, including keys that are already stored.

A request can instead be answered with:

- `Refused(reason)`. A `PrepareLoad` is refused unless the engine holds a pin for each time a key is named, and a request whose handling raises is refused. `Attach` is refused as described below.
- `UnknownClient`, for any request but `Attach` from a connection that is not an attached scheduler: a GPU worker's connection after its `Attach`, a scheduler's after `Leave`, or a scheduler's after another connection attached with its `client_id`.

A message that does not decode is dropped, and so is a notice from a connection that is not an attached scheduler.

## Notices

| Message | Fields | Effect |
|---|---|---|
| `CompleteTransfers` | `transfers`: `(keys, store, success)` per job, in the order the GPU workers reported them | The finished jobs. A load's pins are released, whether it succeeded or not. A store's chunks become readable on success and are dropped on failure; keys not handed to this engine are ignored. |
| `RequestFinished` | `req_id` | vLLM's `on_request_finished`: the cache policy applies the request's accesses. |
| `ReleaseHits` | `hits`: `(key, count)` pairs | Committed keys that will not be loaded: at the end of a step, the step's committed keys that were not loaded, and at once, those of a commit the engine replaced or dropped. Up to `count` pins on each key are released. |
| `Leave` | | The engine is stopping and its copies have finished. Its requests finish, its pins are released, its writes fail, and the server forgets it. |

## Attach

The first `Attach` with a rank creates the pool from its `kv_bytes_per_chunk`, and is answered once the server has pre-faulted it. The server refuses:

- an `Attach` of another protocol version;
- a scheduler's `Attach` before any GPU worker has attached;
- an `Attach` when the pool cannot be created: the pool holds no chunk of `kv_bytes_per_chunk` bytes, the cache policy fails to start, or the region's files cannot be created. Nothing is created, and the next worker's `Attach` tries again;
- an `Attach` whose `kv_bytes_per_chunk` differs from the region's, since every engine copies with the chunk size it sends.

Every other `Attach` is answered with the region.

`ShmFileRegion`, the region in `AttachOk`, is a msgpack map with a `type` entry holding `ShmFileRegion`, and `region_id`, `num_chunks`, `kv_bytes_per_chunk` and `segments`: one `(path, offset, length)` per segment file, in region order.

## One engine step

At start, each GPU worker sends `Attach` with its rank, maps the region from the reply and closes its connection; then the scheduler sends `Attach` with no rank. In each step the scheduler sends:

```
engine                                   server
  Lookup(req, key) ─────────────────────▶  pins nothing
  ◀──────────────────────────────── LookupOk(hit)
  CommitHits(req, keys to load) ────────▶  pins every key, or none
  ◀──────────────────────────────── Committed
  PrepareLoad(req, keys) ───────────────▶  the commit's chunk ids
  ◀──────────────────────────────── LoadSpec(chunk ids)
  PrepareStore(req, keys) ──────────────▶  allocates, evicting if needed
  ◀──────────────────────────────── StoreSpec(keys to store, chunk ids)
  RequestFinished(req) ─────────────────▶  for each request finished since the last step
  ReleaseHits(unloaded commits) ────────▶  releases their pins      (end of step)
```

Once the GPU workers report finished copies, the scheduler sends them in one `CompleteTransfers`, at most one per step; a step with none sends nothing. At shutdown, after its workers have stopped, the scheduler sends `Leave`.
