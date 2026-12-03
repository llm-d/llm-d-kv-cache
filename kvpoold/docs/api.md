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
| `Lookup` | `req_id`, `key` | `LookupOk(result)`: `miss`, `hit` or `hit_pending`. A `hit` is pinned for the engine. |
| `PrepareLoad` | `req_id`, `keys`, `positions` | `LoadSpec(chunk_ids)`, in order; each key's pin carries its load. |
| `PrepareStore` | `req_id`, `keys`, `positions` | `StoreSpec(keys_to_store, chunk_ids)`, in order; or `NoSpace` when the pool cannot evict enough. |

`positions` gives each key's end-token position in the request, or None; vLLM's cache policies order a request's keys by it.

A request can instead be answered with:

- `Refused(reason)`. A `PrepareLoad` is refused unless the engine holds a pin for each time a key is named, and a request whose handling raises is refused. `Attach` is refused as described below.
- `UnknownClient`, for any request but `Attach` from a connection that is not an attached scheduler: a GPU worker's connection after its `Attach`, a scheduler's after `Leave`, or a scheduler's after another connection attached with its `client_id`.

A message that does not decode is dropped, and so is a notice from a connection that is not an attached scheduler.

## Notices

| Message | Fields | Effect |
|---|---|---|
| `CompleteLoad` | `keys` | The loads are done; their pins are released. |
| `CompleteStore` | `keys`, `success` | The stores are done. On success the chunks become readable; on failure they are dropped. Keys not handed to this engine are ignored. |
| `RequestFinished` | `req_id` | vLLM's `on_request_finished`: the cache policy applies the request's accesses. |
| `ReleaseHits` | `hits`: `(key, count)` pairs | The step's hits that were not loaded; up to `count` pins on each key are released. |
| `Leave` | | The engine is stopping and its copies have finished. Its requests finish, its pins are released, its writes fail, and the server forgets it. |

## Attach

The first `Attach` with a rank creates the pool from its `kv_bytes_per_chunk`, and is answered once the server has pre-faulted it. The server refuses:

- an `Attach` of another protocol version;
- a scheduler's `Attach` before any GPU worker has attached;
- an `Attach` when the pool cannot be created: the pool holds no chunk of `kv_bytes_per_chunk` bytes, the cache policy fails to start, or the region's files cannot be created. Nothing is created, and the next worker's `Attach` tries again.

Every other `Attach` is answered with the region, whatever its `kv_bytes_per_chunk`.

`ShmFileRegion`, the region in `AttachOk`, is a msgpack map with a `type` entry holding `ShmFileRegion`, and `region_id`, `num_chunks`, `kv_bytes_per_chunk` and `segments`: one `(path, offset, length)` per segment file, in region order.

## One engine step

At start, each GPU worker sends `Attach` with its rank, maps the region from the reply and closes its connection; then the scheduler sends `Attach` with no rank. In each step the scheduler sends:

```
engine                                   server
  Lookup(req, key) ─────────────────────▶  pins a hit
  ◀──────────────────────────────── LookupOk(hit)
  PrepareLoad(req, hit keys) ───────────▶  pins carry the loads; records the access
  ◀──────────────────────────────── LoadSpec(chunk ids)
  PrepareStore(req, keys) ──────────────▶  allocates, evicting if needed
  ◀──────────────────────────────── StoreSpec(keys to store, chunk ids)
  RequestFinished(req) ─────────────────▶  for each request finished since the last step
  ReleaseHits(unloaded hits) ───────────▶  releases their pins      (end of step)
```

A later step, once the GPU workers' copies are done, sends `CompleteLoad(keys)` and `CompleteStore(keys, success)`. At shutdown, after its workers have stopped, the scheduler sends `Leave`.
