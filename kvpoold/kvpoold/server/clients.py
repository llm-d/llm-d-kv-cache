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

from vllm.v1.kv_offload.base import StoreTrigger


@dataclass(frozen=True)
class Write:
    """One key the client fills: why it is stored, and which call reserved it."""

    call_id: int
    """The call id of the ``PrepareStore`` that reserved it, which ``Release`` names."""
    trigger: StoreTrigger
    """Why the engine stores it, which the manager is told when the store completes."""


@dataclass
class ClientContext:
    """One engine, from its first accepted attach."""

    client_id: str
    """Engine id."""
    pins: dict[bytes, int] = field(default_factory=dict)
    """Key to the number of pins on it: committed keys, and keys being loaded; the
    client's share of the key's ref_cnt."""
    commits: dict[int, set[bytes]] = field(default_factory=dict)
    """Each commit's keys whose pin no load took yet, by the call id of its
    ``CommitHits``: the pins ``Release`` releases. A commit pins each of its keys
    once. A load's pins are in ``pins`` only."""
    writes: dict[bytes, Write] = field(default_factory=dict)
    """Keys with ref_cnt -1 the client fills."""
    requests: dict[str, dict[bytes, int]] = field(default_factory=dict)
    """Request id to the end-token position of each of its keys that the engine
    sent, for the cache policy's ordering. The manager keeps the rest of the
    request's state by its id."""
