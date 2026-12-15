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
| `Attach` | `version`, `client_id` (vLLM's engine id), `rank` (the GPU worker's rank; None on the engine's request connection), `kv_bytes_per_chunk` (the bytes of one chunk for the whole engine) | `AttachOk(region)` |
| `Lookup` | `req_id`, `key` | `LookupOk(result)`: `miss`, `hit` or `hit_pending`. It pins nothing. |
| `CommitHits` | `req_id`, `keys` (every key the request's load will read) | `Committed(chunk_ids)` when every key is readable: each is pinned for the engine, the chunk ids are in the order of `keys`, and no access is recorded yet. `NotCommitted` when one is not, for example because it was evicted since its lookup: nothing is pinned, and the engine computes the tokens instead. |
| `PrepareStore` | `req_id`, `keys`, `positions` | `StoreSpec(keys_to_store, chunk_ids, keys_to_retry)`: the keys to store and their chunk ids, in order, and the keys to offer again in a later step; or `NoSpace` when the pool cannot evict enough. |

`positions` gives each key's end-token position in the request, or None; vLLM's cache policies order a request's keys by it.

When the offered keys do not all fit, the pool stores the ones that do, lowest positions first, and evicts every idle chunk of every engine to make room. `keys_to_retry` is vLLM's: within a KV cache group, the offered keys from the first one that did not fit on, including keys that are already stored.

A request can instead be answered with:

- `Refused(reason)`, for a request whose handling raises. `Attach` is refused as described below.
- `UnknownClient`, for any request but `Attach` from a connection that is not an attached engine request connection: a GPU worker's connection after its `Attach`, the engine's request connection after `Leave`, or one after another connection attached with its `client_id`.

A message that does not decode is dropped, and so is a notice from a connection that is not an attached engine request connection.

## Notices

| Message | Fields | Effect |
|---|---|---|
| `CompleteTransfers` | `transfers`: `(keys, store, success)` per job, in the order the GPU workers reported them | The finished jobs. A load's pins are released, whether it succeeded or not. A store's chunks become readable on success and are dropped on failure; keys not handed to this engine are ignored. |
| `PrepareLoad` | `req_id`, `keys`, `positions` | vLLM's `prepare_load`: the request loads these keys, which it committed. The load reads the chunk ids `Committed` returned, whose pins keep those chunks, so nothing comes back. The server records the load as a use of the keys: the cache policy's access and the peers' demand. A key the engine holds fewer pins on than the load names it is not recorded, and the server logs a warning. |
| `RequestFinished` | `req_id` | vLLM's `on_request_finished`: the cache policy applies the request's accesses. |
| `ReleaseHits` | `hits`: `(key, count)` pairs | Committed keys that will not be loaded: at the end of a step, the step's committed keys that were not loaded, and at once, those of a commit the engine replaced or dropped. Up to `count` pins on each key are released. |
| `Leave` | | The engine is stopping and its copies have finished. Its requests finish, its pins are released, its writes fail, and the server forgets it. |

## Attach

The pool and its region exist from the server's start, so a GPU worker or the engine's request connection may attach in any order. The server refuses:

- an `Attach` of another protocol version;
- an `Attach` whose `kv_bytes_per_chunk` differs from the region's (the server's `--kv-bytes-per-chunk`), since every engine copies with the chunk size it sends.

Every other `Attach` is answered with the region.

`ShmFileRegion`, the region in `AttachOk`, is a msgpack map with a `type` entry holding `ShmFileRegion`, and `region_id`, `num_chunks`, `kv_bytes_per_chunk` and `segments`: one `(path, offset, length)` per segment file, in region order.

## One engine step

At start, each GPU worker sends `Attach` with its rank, maps the region from the reply and closes its connection; then the engine's request connection sends `Attach` with no rank. In each step the engine's request connection sends:

```
engine                                   server
  Lookup(req, key) ─────────────────────▶  pins nothing
  ◀──────────────────────────────── LookupOk(hit)
  CommitHits(req, keys to load) ────────▶  pins every key, or none
  ◀──────────────────────────────── Committed(chunk ids)
  PrepareLoad(req, keys) ───────────────▶  records the load; no reply
  PrepareStore(req, keys) ──────────────▶  allocates, evicting if needed
  ◀──────────────────────────────── StoreSpec(keys to store, chunk ids)
  RequestFinished(req) ─────────────────▶  for each request finished since the last step
  ReleaseHits(unloaded commits) ────────▶  releases their pins      (end of step)
```

Once the GPU workers report finished copies, the engine's request connection sends them in one `CompleteTransfers`, at most one per step; a step with none sends nothing. At shutdown, after its workers have stopped, it sends `Leave`.
