# Deployment

`kvpoold` runs once per node, as a DaemonSet on the nodes that run engines. The engines on a node attach to that node's `kvpoold` over a Unix socket in the host's `/dev/shm`, and map the pool's region from the same directory.

The manifests are in `kvpoold/deploy/`:

| File | Contents |
|---|---|
| `service-account.yaml` | The ServiceAccount both pods run as. Apply it first, on every cluster. |
| `openshift-scc.yaml` | OpenShift only: the SCC, and the ClusterRole and RoleBinding that let the ServiceAccount use it. Needs cluster-admin. |
| `daemonset.yaml` | `kvpoold`, once per engine node. |
| `engine-example.yaml` | One engine that offloads to it: a Deployment of one `vllm serve` replica. |
| `vllm.env` | The vLLM commit both pods run, and its wheel. The server's image is built from it, and the engine installs from it. |
| `kustomization.yaml` | Everything above except `openshift-scc.yaml`, with `vllm.env` as the `vllm-version` ConfigMap the engine reads. |

```bash
oc apply -f kvpoold/deploy/openshift-scc.yaml   # OpenShift only, cluster-admin
oc apply -k kvpoold/deploy/
```

`engine-example.yaml` needs the ConfigMap the kustomization makes, so apply the directory with `-k`, not the file with `-f`.

Both pods run on the nodes labelled `node.llm-d/kvpoold=true`, and nowhere else:

```bash
oc label node <node> node.llm-d/kvpoold=true
```

**Namespaces.** Both pods name the ServiceAccount `kvpoold`, since that is what an SCC is granted to. A ServiceAccount belongs to one namespace, so a second namespace that runs `kvpoold` or an engine applies its own copy of `service-account.yaml` (and on OpenShift, its own copy of the `RoleBinding` from `openshift-scc.yaml`). Whether an engine in another namespace than the `kvpoold` it reaches can open the socket and the region's files is untested; see SELinux below.

**OpenShift.** `openshift-scc.yaml` is OpenShift only and needs cluster-admin: an SCC is cluster-scoped, and a ClusterRole can only be created by someone allowed to grant its verbs.

## Security

Both pods need things a default namespace refuses, and the permissions that allow them are coarse. What one grants is worth knowing before applying it.

**What the SCC allows.** Anything running as the `kvpoold` ServiceAccount may mount any host path (`allowHostDirVolumePlugin`), run as any user including root, keep any SELinux type and level, and add `IPC_LOCK`. Each of those is a field the SCC leaves to the pod rather than a list it narrows, because `kvpoold` and an engine need different values of them. The consequence is that anyone who can create a pod with that ServiceAccount can mount the node's filesystems and run as root on it, which is effectively root on the node. Limit who may create pods in the namespace that holds the ServiceAccount, and run the two pods in a namespace of their own rather than in one shared with other workloads.

**Without OpenShift.** Pod Security admits the pods only in a namespace whose level is `privileged`: the `baseline` level forbids `hostPath` volumes, the `spc_t` SELinux type and the `IPC_LOCK` capability, all three of which both pods set. Label the namespace accordingly:

```bash
kubectl label namespace <namespace> pod-security.kubernetes.io/enforce=privileged
```

That label is the same grant as the SCC, by another mechanism, and carries the same caveat: a namespace at `privileged` admits any pod at all.

**The pods' own permissions.** Neither pod gets Kubernetes API access: both set `automountServiceAccountToken: false`, and the ServiceAccount has no role and no binding. The SCC is the only thing it grants.

## The `kvpoold` DaemonSet

- **Shared memory.** Mount the host's `/dev/shm` (a `hostPath` volume) at the same path in `kvpoold` and in every engine pod, e.g. `/host-shm`. The server sends engines the absolute paths of the region's files, and the socket is there too.
- **Memory.** `kvpoold` pre-faults the whole pool at start, before it binds its socket, so the pages are charged to its pod and a pool that does not fit fails its start. Set its memory to `--pool-bytes` plus the process's own memory, with requests equal to limits for CPU and memory, so the pod is not among the first evicted under memory pressure: evicting `kvpoold` loses the pool and frees none of its memory, which stays in the host's `/dev/shm`. The host's `/dev/shm` must also have room for the pool. A region kept after a clean stop is not pre-faulted again: its pages stay charged where they were first faulted, not to the new pod.
- **Permissions.** The region's files (`0660`) and the socket (`0770`) belong to `kvpoold`'s group, its `runAsGroup`, and are open to that group only. Every engine pod `kvpoold` serves must have the same gid, as its `runAsGroup` or in its `supplementalGroups`; an engine outside the group cannot connect, and serves without the pool. The image's default group is 0, which OpenShift gives every pod. Its entrypoint sets the umask `0007` that gives the socket its group access; keep it if you replace the entrypoint.
- **Nodes.** Run `kvpoold` only on the engines' nodes, with a `nodeSelector` for them and tolerations for their taints.
- **SELinux.** On SELinux nodes, as on OpenShift, run `kvpoold` and the engine pods with `seLinuxOptions.type: spc_t`. A container's default type, `container_t`, cannot create or open files in the host's `/dev/shm`, which is `tmpfs_t`. On OpenShift, the pods' service account needs an SCC that allows `hostPath` volumes and that type, e.g. `privileged`.
- **Image.** `kvpoold` and the engines run the same vLLM, since both split the region into the same segment files. See [upstream-versions.md](upstream-versions.md).
- **Updates.** Use `updateStrategy: OnDelete`, and restart a node's `kvpoold` only together with its engines. A clean stop of `kvpoold` keeps the pool's contents: its region's files and records are restored by the next start, and the engines restarting after it find the same chunks. The engines still running at the stop serve without the pool while it is down and attach again once the new instance is back with the same region. A crash, a failed save or a pod killed before the save starts the next instance with a new, empty pool, and the engines running then serve without the pool until they restart.
- **A stable address.** A client reconnects to the address it was given, so the server's address must stay the same across a restart. An `ipc://` path in the shared hostPath does. Over TCP a DaemonSet pod's IP changes when it is recreated, so the server must listen on a stable address: `hostNetwork` with the node IP or localhost, or a Service with `internalTrafficPolicy: Local`. Use an IP, not a DNS name: whether libzmq resolves a name again on reconnect is not verified. `--region-dir` must be kept across the clean stop, since the snapshot and the region files are there.

## `kvpoold` flags

```bash
kvpoold \
    --pool-bytes $((64 << 30)) \
    --kv-bytes-per-chunk <engines' chunk size> \
    --address ipc:///host-shm/kvpoold.sock \
    --region-dir /host-shm
```

| Flag | Default | Meaning |
|---|---|---|
| `--pool-bytes` | required | Size of the pool. It holds `--pool-bytes` divided by `--kv-bytes-per-chunk` chunks. |
| `--kv-bytes-per-chunk` | required | Size of one chunk: the engines' chunk size (see below). A multiple of the page size. |
| `--address` | required | ZMQ endpoint to bind; engines set it as `kvpoold_address`. |
| `--region-dir` | required | Directory for the region's files (`kvpoold.mmap*`) and the snapshot (`kvpoold.snapshot`), used as its canonical path. A clean stop keeps the region's files for the next start; without a usable snapshot, the server removes them at start. |
| `--cache-policy` | `lru` | vLLM's cache policy for the pool: `lru` or `arc`. |
| `--cache-policy-module-path` | none | Module to load `--cache-policy` from when it is not built into vLLM. |
| `--lease-seconds` | `30` | How long a commit or store reservation is held before the server asks its client for it with `Reclaim`. |
| `--transfer-timeout-seconds` | `300` | How long a chunk is held for a copy that may still be running: a load, a write, or an unanswered reclaim. Must be at least `--lease-seconds`. |
| `--log-level` | `INFO` | Level of the server's log. |

SIGTERM and SIGINT stop the server cleanly: it answers the messages already queued and saves the snapshot, which can take a moment for a large pool. Size the pod's termination grace period to cover the drain and the save; a pod killed before the save finishes leaves no snapshot, and the next start is empty.

### The chunk size

`--kv-bytes-per-chunk` is the chunk size every engine on the node attaches with, vLLM's `kv_bytes_per_chunk` for the CPU tier. It follows from the engine's model, KV cache dtype, block size, `blocks_per_chunk` and parallel layout, so every engine on the node has the same one when they all run the same model and config. An engine that attaches with another size is refused and serves without the pool, and its log names both sizes:

```
the pool server refused the attach: a chunk of 9437184 bytes; the pool's chunks are 2359296 bytes (kvpoold's --kv-bytes-per-chunk)
```

With vLLM's default `blocks_per_chunk` of 1, a chunk is one GPU block's KV bytes for the whole model: `block_size × 2 × layers × kv_heads × head_dim × dtype_bytes`, rounded up to the page size. vLLM's default block size is 64 tokens. An attention backend can pick another one, and `--block-size` sets it explicitly. The size does not depend on the TP degree. For example:

| Model (bf16 KV cache, block size 64) | `--kv-bytes-per-chunk` |
|---|---|
| Llama-3.1-8B (32 layers, 8 KV heads, head dim 128) | 8388608 |
| Qwen3-8B (36, 8, 128) | 9437184 |
| Llama-3.1-70B (80, 8, 128) | 20971520 |

A larger `blocks_per_chunk` multiplies it, and an fp8 KV cache halves it. To check the size, start one engine against `kvpoold` and set `--kv-bytes-per-chunk` to the size its log names if it differs.

## Images

The two pod kinds run different images: the server never touches a GPU, and an engine cannot do without one. Both are pinned to fixed tags, so what a node runs is what a release published, and both run the same vLLM, since they split the region into the same segment files.

**The server's image** is `ghcr.io/llm-d/kvpoold:<version>`, the version `deploy/daemonset.yaml` names. Its releases are tagged `kvpoold-v<version>`: the repository's own `v<version>` tags number over 30 and its next one is `v1.0.x`, so a kvpoold image published under those would never carry the version the manifest names. `.github/workflows/ci-release-kvpoold.yaml` builds `kvpoold/Dockerfile` and publishes it when a `kvpoold-v` tag is pushed, and on no other event: a GitHub release published from the tag does not build again. The job first checks that `deploy/daemonset.yaml`, the Makefile's `TAG` and `deploy/engine-example.yaml`'s `KVPOOLD_REF` name the version the git tag stands for, and fails before building if any does not, or if that image tag is already published, so a release tag always names the image nodes first pulled under it. To release a version, set all three to it, merge, then tag the merge commit:

```bash
git tag kvpoold-v0.2.0 && git push origin kvpoold-v0.2.0   # image tag v0.2.0
```

To build the image tag locally instead:

```bash
cd kvpoold && make docker-build   # ghcr.io/llm-d/kvpoold:v0.2.0
```

`ci-kvpoold.yaml` builds the image on every pull request and publishes nothing.

**Dev images.** `.github/workflows/ci-dev-kvpoold.yaml` builds the image on every push to `main` that changes what it is built from (the package, `pyproject.toml`, the `Dockerfile` and `deploy/vllm.env`), and publishes it under two tags: `sha-<short commit>`, which names that build for good, and `main`, which moves to the newest build. To run a given commit's server, or roll back to one, pin its `sha-` tag:

```bash
oc set image daemonset/kvpoold kvpoold=ghcr.io/llm-d/kvpoold:sha-<short commit>
```

Do not run `main` under `imagePullPolicy: IfNotPresent`: each node keeps the build it pulled first, so nodes end up on different servers.

**Testing a branch.** CI publishes no image of unmerged code, so a branch is tested from an image you build and push yourself, to any registry you can push to. The tracked manifests keep naming the release; `make dev-deploy` applies them through the overlay `kvpoold/dev/`, filling in its values from `dev/dev.env`, which it writes and git ignores. The overlay runs the server from your image, with `imagePullPolicy: Always` so a re-pushed tag is pulled again, and installs the engine's `kvpoold` package from your fork at your commit, so both sides run the branch:

```bash
cd kvpoold
git push origin HEAD                                   # the engine installs the package from this commit
make dev-image  DEV_IMAGE=quay.io/<you>/kvpoold        # build and push <image>:dev-<short commit>
make dev-deploy DEV_IMAGE=quay.io/<you>/kvpoold        # apply deploy/ with that image and commit
```

| Variable | Default | What it sets |
|---|---|---|
| `DEV_IMAGE` | none; required | The server's image repository |
| `DEV_TAG` | `dev-<short HEAD>` | The server's image tag |
| `DEV_REPO` | `origin`'s GitHub repository | The engine's `KVPOOLD_REPO` |
| `DEV_REF` | `HEAD` | The engine's `KVPOOLD_REF` |

Uncommitted edits reach the server's image but not the engine, which installs from a pushed commit. To rebuild without a new commit, run `make dev-image` again and restart the DaemonSet's pods (`oc rollout restart daemonset/kvpoold`). In a fork, the `CI - Dev - kvpoold Image` workflow can build the image instead: run it on the branch from the Actions tab and set `DEV_IMAGE=ghcr.io/<you>/kvpoold DEV_TAG=sha-<short commit>`.

**The engine's image** is a vLLM GPU image with the same vLLM and the `kvpoold` package installed, which is what registers `KVPooldOffloadingSpec`. No `vllm/vllm-openai` image is built from the pinned vLLM commit, so `engine-example.yaml` starts from the release image `vllm/vllm-openai:v0.35.0` and installs the pinned vLLM wheel over it. The wheel's requirements are installed too, because they change between vLLM commits, but the image's torch stack is kept: a constraints file pins `torch`, `torchvision`, `torchaudio` and `triton` to the versions the image has. That works only on an image with the same torch, and the wheel's commit and that release both require torch 2.14.0. A release tag is used because nightly tags are pruned. The `kvpoold` package is installed with `--no-deps`, since the image already has what it needs:

```dockerfile
FROM docker.io/vllm/vllm-openai:v0.35.0
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio|triton)==' > /tmp/torch-stack.txt && \
    pip install --constraint /tmp/torch-stack.txt "https://wheels.vllm.ai/<commit>/vllm-<version>-<tags>.whl"
COPY kvpoold/ /src/kvpoold/
RUN pip install --no-deps /src/kvpoold
```

`engine-example.yaml` does that inline at pod start instead. It installs `kvpoold/` from the git ref `KVPOOLD_REF` names, which is the release tag of the server's version (`kvpoold-v0.2.0`), so the engine and the server run the same release. The ref exists once that tag is pushed. To run an engine before then, or from a branch, set it to a commit or branch of `llm-d/llm-d-kv-cache` whose tree holds `kvpoold/`:

```bash
oc set env deployment/vllm-engine KVPOOLD_REF=<commit>
```

Building the image once, with both installs baked in, is the better choice for anything beyond a test: an install at start lengthens every restart, and two engines that start minutes apart install the same thing twice.

## Engines

`engine-example.yaml` is a Deployment of one `vllm serve` replica. It mounts the same host's `/dev/shm`, has `kvpoold`'s group, and installs vLLM at the commit `kvpoold` runs and then the `kvpoold` package, which registers `KVPooldOffloadingSpec` with vLLM.

It uses `strategy: Recreate`, not a rolling update: on a node with one GPU the replacement pod cannot start until the old one gives the GPU up, and a rolling update would wait for it forever. It costs the pool whatever pins the old engine held. A pod that shuts down cleanly sends `Leave`; one still running when its 30-second termination grace period ends is killed without it, and its pins hold their chunks until the server frees them, `--transfer-timeout-seconds` after it notices the engine is gone (README, Limits).

Three things in it are not defaults, and an engine without them serves without the pool:

- **The group.** `runAsGroup: 0`, the gid of the socket (`0770`) and the region's files (`0660`). The pod also sets `runAsUser: 0`, as the image ships that way and root is in group 0.
- **The SELinux type.** `seLinuxOptions.type: spc_t`, as on the DaemonSet: it is what can create and open files in the host's `/dev/shm`, whose own type is `tmpfs_t`.
- **`IPC_LOCK`.** The offloading worker pins the mapped region with `cudaHostRegister()`, which locks the pages.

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

| Key | Default | Meaning |
|---|---|---|
| `kvpoold_address` | required | The server's `--address`. |
| `attach_timeout_ms` | 300000 | How long each process waits for the server to connect, and again for its attach answer. The server binds its socket once it has pre-faulted the pool, so an engine that starts with it waits out the pre-fault. |
| `call_timeout_ms` | 1000 | How long the engine's request connection waits for one reply. Without an answer in time, the engine serves without the pool. |
| `kv_load_failure_policy` | `fail` (vLLM's); set `recompute` | A load that the engine committed to before it detached from the server fails, since the server may have released the chunks. `recompute` computes the request's tokens instead of ending the request with an error. |

Every engine on the node runs the same model, config and layout, with the same `--prefix-caching-hash-algo` and `PYTHONHASHSEED`. Nothing checks it; see the README's Limits.
