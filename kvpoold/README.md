# kvpoold

One CPU KV-cache pool per node, shared by every vLLM engine on it.

`kvpoold` is a per-node server that owns the pool's records. Each engine selects `KVPooldOffloadingSpec` in `--kv-transfer-config`. Its offloading manager sends every call that reads or changes the pool to `kvpoold`, and its GPU workers copy KV data directly to and from a shared region in the host's `/dev/shm`. An engine's stored chunks are hits for every other engine on the node.

The design is in the RFC, [llm-d/llm-d#3047](https://github.com/llm-d/llm-d/issues/3047).

## Quick start

Run the server, on a node where it and the engines mount the host's `/dev/shm` at `/host-shm`:

```bash
kvpoold \
    --pool-bytes $((64 << 30)) \
    --kv-bytes-per-chunk <engines' chunk size> \
    --address ipc:///host-shm/kvpoold.sock \
    --region-dir /host-shm
```

Point each engine at it:

```bash
vllm serve <model> --kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "KVPooldOffloadingSpec",
    "canonical_layout": true,
    "kvpoold_address": "ipc:///host-shm/kvpoold.sock"
  },
  "kv_load_failure_policy": "recompute"}'
```

The engine sets no pool size and no region location; both come from the server. The server's `--kv-bytes-per-chunk` must be the engines' chunk size: an engine with another one serves without the pool, and its log names its size. Every flag and key is in [docs/deployment.md](docs/deployment.md).

On Kubernetes, `deploy/` has the manifests: the ServiceAccount both pods run as, a DaemonSet for the server, an engine next to it, and the OpenShift permissions the ServiceAccount needs. See [docs/deployment.md](docs/deployment.md).

## Docs

- [docs/architecture.md](docs/architecture.md): the pool and its region, pins and writes, engines without the pool, start and stop, logging.
- [docs/api.md](docs/api.md): the messages between engines and the server, and the messages of one engine step.
- [docs/deployment.md](docs/deployment.md): running `kvpoold` as a DaemonSet, its flags, and configuring an engine.
- [docs/upstream-versions.md](docs/upstream-versions.md): the vLLM that kvpoold is tested with, and what it uses from it.

## Layout

- `kvpoold/api/v1/`: the wire protocol, which does not import vLLM: `messages.py`, and the region descriptor in `region.py`.
- `kvpoold/client/`: one engine process's side of the protocol, independent of the engine: `KVPooldClient`, over the DEALER transport in `session.py`.
- `kvpoold/adapters/vllm/`: the vLLM adapter: `KVPooldOffloadingSpec` (`spec.py`), the `KVPooldOffloadingManager` over `KVPooldClient` (`manager.py`), and the `vllm.general_plugins` registration (`plugin.py`).
- `kvpoold/server/`: the server: the CLI and `ServerConfig`, the request loop (`app.py`), the records (`pool.py`), the engines' state (`clients.py`), and the region (`region.py`).
- `deploy/`: the Kubernetes manifests: `service-account.yaml`, `daemonset.yaml`, `engine-example.yaml`, `openshift-scc.yaml`, `vllm.env` (the vLLM commit), and `kustomization.yaml`.
- `tests/`: unit tests, by package.

## Limits

- An engine that dies without sending `Leave` holds its pins and its in-flight writes until the server notices: after three missed probes (about three seconds), plus `--transfer-timeout-seconds` (300 by default). Until then, those chunks cannot be evicted.
- A clean restart of the server keeps the pool's contents: the region's files and the records are restored, and the chunks restored as being copied are held for `--transfer-timeout-seconds`. The engines running at the restart serve without the pool while the server is down, then attach to it again once it is back and serves the same region. After a crash, a failed save, and with a cache policy loaded from a module path, the pool starts empty and with a new region, and the engines running then serve without the pool until they restart.
- Every engine on the node must run the same model, config and layout, with the same block hash function and `PYTHONHASHSEED`, and nothing checks it. An engine with another layout corrupts chunks or crashes a worker with SIGBUS. An engine with another model that has the same tokenizer and layout loads the wrong KV.
- The pool publishes no KV events.
- A load of a chunk that is still being written is not waited for: vLLM commits to such a chunk and holds the request until it is readable, but the server pins only readable chunks, so it answers `NotCommitted` and vLLM computes those tokens.
- A load from the pool takes two steps more than one vLLM's own CPU tier answers at once: a key's first lookup, and the request's commit, are each answered in a later step, when the server's reply has arrived.
- A store of computed chunks waits one step for the server's reply: the first offer of the chunks stores nothing, and the next offer of the same chunks stores them. A finished request's GPU blocks are free for other requests while its tail waits, so a chunk whose block is reused in that step is not stored.
- A load of an engine that detached from the server after its commit fails: the server may have released the chunks since. vLLM then applies `kv_load_failure_policy`, so set it to `recompute`; its default, `fail`, ends the request with an error. A load vLLM runs within the step it schedules the request (a sync load) cannot be failed, so its engine stops with an error.
- `KVPooldOffloadingManager` does not override vLLM's `reset_cache`, so an engine's connector cache reset does not reach the pool. vLLM resets the connector on `/pause` (by default with `clear_cache`, which weight updates use), on sleep and on release of KV cache memory, and on `/reset_prefix_cache` only with `reset_external`. After such a reset, the pool keeps its chunks. Block hashes cover token ids only, so those chunks stay hits for the same keys, and after a weight update an engine can load KV computed with the old weights. vLLM drops the completions of the copies in flight at the reset, so the engine never sends them in `CompleteTransfers`, and their pins and writes are held until the engine leaves.
- An attach waits up to `attach_timeout_ms` for a server to connect, then up to the same again for its reply. With no `kvpoold` running on the node, each GPU worker waits the full `attach_timeout_ms` (the workers wait in parallel), and then the scheduler waits it again, so at the default 300 000 ms an engine starts serving without the pool after about 10 minutes. Such an engine serves without the pool until it restarts, even once `kvpoold` comes up: its workers never mapped the region. Start `kvpoold` before the engines.

## Development

```bash
pip install -e ".[dev]"
make test lint
```

The package imports vLLM internals, so run the tests against the vLLM it is tested with (see [docs/upstream-versions.md](docs/upstream-versions.md)).
