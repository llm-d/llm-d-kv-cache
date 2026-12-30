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

"""``ServerConfig``: everything a pool server is started with."""

import mmap
import os
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ServerConfig:
    address: str
    """ZMQ endpoint the server binds, e.g. ``ipc:///host-shm/kvpoold.sock``."""
    region_dir: str
    """Directory for the region's files, e.g. ``/host-shm``. Normalized to an
    absolute path with no trailing slash or ``..``, the form the region's paths
    are compared against. Symlinks are kept: engines open the paths the server
    sends them, in their own containers."""
    pool_bytes: int
    """Size of the shared CPU pool."""
    kv_bytes_per_chunk: int
    """Size of one chunk of the pool: the ``kv_bytes_per_chunk`` that every engine
    on the node attaches with. The pool holds ``pool_bytes // kv_bytes_per_chunk``
    chunks."""
    cache_policy: str = "lru"
    """vLLM's cache policy for the pool, by name."""
    cache_policy_module_path: str | None = None
    """Module to load ``cache_policy`` from when it is not one of vLLM's built-in policies."""
    lease_seconds: float = 30.0
    """How long a commit or store reservation lasts before the server sends a
    ``Reclaim`` for it."""
    transfer_timeout_seconds: float = 300.0
    """How long the server waits for a copy before freeing its chunks itself. Covers
    loads and stores that never complete, and reclaims that get no answer."""

    def __post_init__(self) -> None:
        # One spelling of the directory, so the region's paths compare equal to it.
        object.__setattr__(self, "region_dir", os.path.normpath(os.path.abspath(self.region_dir)))
        # vLLM's region maps whole pages per chunk.
        if self.kv_bytes_per_chunk <= 0 or self.kv_bytes_per_chunk % mmap.PAGESIZE:
            raise ValueError(
                f"the chunk size must be a positive multiple of the page size ({mmap.PAGESIZE} bytes), "
                f"not {self.kv_bytes_per_chunk} bytes"
            )
        if self.pool_bytes < self.kv_bytes_per_chunk:
            raise ValueError(f"a pool of {self.pool_bytes} bytes holds no chunk of {self.kv_bytes_per_chunk} bytes")
        if self.lease_seconds <= 0:
            raise ValueError(f"the lease must last some time, not {self.lease_seconds} seconds")
        if self.transfer_timeout_seconds < self.lease_seconds:
            raise ValueError(
                f"the transfer timeout ({self.transfer_timeout_seconds} s) must be at least the lease "
                f"({self.lease_seconds} s): it bounds a copy, which a lease does not"
            )

    @property
    def num_chunks(self) -> int:
        """How many chunks the pool holds."""
        return self.pool_bytes // self.kv_bytes_per_chunk
