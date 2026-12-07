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

"""The pool server's state for each engine attached to it."""

from dataclasses import dataclass, field

from vllm.v1.kv_offload.base import ReqContext


@dataclass
class ClientContext:
    """One engine, from its first accepted attach."""

    client_id: str
    """vLLM's engine id."""
    scheduler: bytes | None = None
    """The scheduler process's ZMQ identity; None until it attaches."""
    pins: dict[bytes, int] = field(default_factory=dict)
    """Key to the number of pins on it: committed keys, and keys being loaded; the
    client's share of the key's ref_cnt."""
    writes: set[bytes] = field(default_factory=set)
    """Keys with ref_cnt -1 the client fills."""
    requests: dict[str, ReqContext] = field(default_factory=dict)
    """Request id to what vLLM's manager and cache policy keep for the request,
    and the positions of its keys."""
    load_chunk_ids: dict[str, list[int]] = field(default_factory=dict)
    """Request id to the chunk ids its commit pinned, until the request loads them.
    A pinned chunk keeps its chunk id, so these are the ids to hand back."""
