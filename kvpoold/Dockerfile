# syntax=docker/dockerfile:1
# Copyright 2025 The llm-d Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The pool server's image. The build context is this directory:
#
#   docker build -f kvpoold/Dockerfile -t ghcr.io/llm-d/kvpoold:dev kvpoold/
#
# The server owns the pool's records and creates the region's files; it never
# copies KV data and never touches the GPU, so this image needs no CUDA and no
# GPU runtime. The engines' image is the one that needs both.

# The vLLM a build is pinned to (docs/upstream-versions.md). Server and engines
# on a node must run the same vLLM, so pin the engines' image to this commit too.
# No release has it, so it comes from that commit's wheel index.
ARG VLLM_COMMIT=b93d6e4c177b74ebb122682ccbf5fba97f44cf02

# The server only imports vLLM's CPU offloading code, so torch is CPU-only here:
# it is a small fraction of a CUDA torch and there is no GPU to load it on.
ARG TORCH_BACKEND=cpu

ARG PYTHON_VERSION=3.12

# Pinned so a uv release cannot change how the pin below resolves.
ARG UV_VERSION=0.9.1


# --- Build: install vLLM at the pinned commit, then kvpoold ------------------

FROM python:${PYTHON_VERSION}-slim AS builder

# Re-declare after FROM so the ARGs are visible in the RUNs below.
ARG VLLM_COMMIT
ARG TORCH_BACKEND
ARG UV_VERSION

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | sh && \
    ln -s /root/.local/bin/uv /usr/local/bin/uv

# vLLM first: it is the largest layer and changes only when the commit does.
# --torch-backend picks the CPU torch build, which the server's CUDA-free
# imports (CPUOffloadingManager, SharedOffloadRegion, make_zmq_socket) are
# happy with.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --torch-backend="${TORCH_BACKEND}" vllm \
        --extra-index-url "https://wheels.vllm.ai/${VLLM_COMMIT}"

# The wheel carries the commit as a local version segment. Fail the build if
# another index won the resolution, rather than ship a server on the wrong
# vLLM: nothing checks server and engine agree.
RUN python -c "import vllm; \
    want = '${VLLM_COMMIT}'[:9]; \
    assert want in vllm.__version__, \
        f'vLLM {vllm.__version__} is not pinned commit {want}'; \
    print('vLLM', vllm.__version__)"

WORKDIR /src

# The package is part of the layer: pyproject takes its version from
# kvpoold.__version__, so metadata generation needs it present.
COPY pyproject.toml README.md ./
COPY kvpoold/ ./kvpoold/

# No --upgrade: vLLM is already at the pinned version and stays there.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system . --extra-index-url "https://wheels.vllm.ai/${VLLM_COMMIT}"


# --- Runtime -----------------------------------------------------------------

FROM python:${PYTHON_VERSION}-slim

ARG PYTHON_VERSION

# Everything installed into the builder's site-packages and bin: vLLM, torch,
# the console script, and uv, which the entrypoint does not need but which
# keeps one COPY for all of /usr/local/bin.
COPY --from=builder /usr/local/lib/python${PYTHON_VERSION}/site-packages /usr/local/lib/python${PYTHON_VERSION}/site-packages
COPY --from=builder /usr/local/bin/ /usr/local/bin/

# Reports reach the container log as they are written.
ENV PYTHONUNBUFFERED=1

# torch and vLLM call getpwuid(), which fails for a numeric uid with no
# passwd entry. Group 0 lets an engine running as another uid open the
# region's 0660 files by sharing gid 0, which is how OpenShift runs pods.
RUN useradd -u 65532 -m -s /usr/sbin/nologin -g 0 nonroot

# Where the host's /dev/shm is mounted, for both the region's files and the
# socket. The server and every engine on the node mount it at the same path,
# so the paths it hands out in the attach reply are the ones they open.
RUN mkdir -p /host-shm && chown 65532:0 /host-shm && chmod 0770 /host-shm

USER 65532:0
WORKDIR /

# --pool-bytes, --address and --region-dir are required, so the deployment
# supplies them; see docs/deployment.md.
#
# The umask is what makes the socket reachable: ZMQ creates it with the process
# umask, so the default 0022 leaves it 0755 and an engine running as another uid
# has its messages dropped with no error. The region's files are 0660 either
# way, but the engine must reach the socket before it ever sees them. 0007
# gives the socket the same group access the region's files have, which is how
# engines in other pods connect through the group they share with the server.
ENTRYPOINT ["sh", "-c", "umask 0007; exec kvpoold \"$@\"", "kvpoold"]
