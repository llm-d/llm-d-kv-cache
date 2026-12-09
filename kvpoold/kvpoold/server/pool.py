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

"""The pool's records, shared by every engine, and each engine's pins and writes on them.

The records are vLLM's own ``CPUOffloadingManager`` over the region's chunks, so
chunk allocation, eviction and the cache policy are vLLM's. The manager sees
vLLM's keys as they are, which every engine shares. The records add who holds
what:

- A pin is one unit of a key's ``ref_cnt``, held by one client. ``lookup`` pins
  nothing. ``commit_hits`` pins every key a request will load, so no other
  client evicts them before this client loads them; ``release_hits`` releases
  the committed keys that were not loaded, and ``complete_load`` releases a
  loaded one. The commit takes vLLM's ``prepare_load`` pin without recording the
  access, so the chunk ids the request loads are resolved once, there, and kept
  until it loads them. The load records the access and the demand, so only a
  commit the request loads is a use of the keys.
- A write is a key with ``ref_cnt`` -1 that one client fills, from
  ``prepare_store`` until ``complete_store``.

Pins and writes last until the client releases them or leaves; ``detach_client``
releases a client's pins and fails its writes.

Each request a client calls about gets a vLLM ``ReqContext``, which carries the
request's state in the manager and the cache policy, and the positions of its
keys. ``request_finished`` hands it to the manager's ``on_request_finished``.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from time import monotonic
from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

from kvpoold.api.v1 import OffloadKey
from kvpoold.server.clients import ClientContext

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import OffloadingConnectorStats

_NO_REQUEST = ReqContext(req_id="")
"""For the manager calls that take a request context and do not read it."""

_TRIGGER = StoreTrigger.ON_COMPUTE
"""The trigger vLLM's store calls require. The pool's manager does not read it,
so every store passes the same one."""


class Pool:
    def __init__(
        self,
        num_chunks: int,
        cache_policy: str = "lru",
        *,
        cache_policy_module_path: str | None = None,
    ) -> None:
        self.manager = CPUOffloadingManager(
            num_chunks,
            cache_policy=cache_policy,
            cache_policy_module_path=cache_policy_module_path,
            enable_events=False,
        )
        self.clients: dict[str, ClientContext] = {}
        """Client id to its context."""

    # --- Calls ----------------------------------------------------------------

    def lookup(self, client: ClientContext, req_id: str, key: OffloadKey) -> LookupResult:
        """vLLM's lookup. It pins nothing."""
        return self.manager.lookup(key, self._req_context(client, req_id))

    def commit_hits(self, client: ClientContext, req_id: str, keys: Sequence[OffloadKey]) -> bool:
        """Pin every key for the client if every one is readable, and return
        whether they were pinned. Nothing is pinned otherwise: a key was evicted,
        or is being written again, since the request looked it up."""
        context = self._req_context(client, req_id)
        # The ids of an earlier commit of this request are stale.
        client.load_chunk_ids.pop(req_id, None)
        if not keys or any(self.manager.lookup(key, context) is not LookupResult.HIT for key in keys):
            return False
        # The pin only: the commit is not the request's access. The load is, and
        # its ``prepare_load`` records it, so a commit the request never loads
        # does not raise the keys' recency.
        spec = self.manager._prepare_load(keys, context, record_access=False)
        assert isinstance(spec, CPULoadStoreSpec)
        client.load_chunk_ids[req_id] = spec.chunk_ids.tolist()
        for key in keys:
            client.pins[key] = client.pins.get(key, 0) + 1
        return True

    def prepare_load(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
    ) -> list[int] | None:
        """The chunk ids the request's commit pinned, in the same order; None when
        the client holds no pin for one of the times a key is named.

        The commit pinned every chunk, and a pinned chunk keeps its chunk id
        until it is evicted, so the ids it resolved still name these keys. The
        request's access and the demand are recorded here, when it loads them, and
        not at its commit: a commit whose keys the request never loads is not a use."""
        if any(client.pins.get(key, 0) < count for key, count in Counter(keys).items()):
            return None
        context = self._req_context(client, req_id, keys, positions)
        chunk_ids = client.load_chunk_ids.pop(req_id, None)
        if chunk_ids is not None:
            # As vLLM's prepare_load records it for a load.
            self.manager._record_request_cache_access(keys, context, reused_keys=keys)
            # One engine's load is a peer demand on the chunk another engine
            # stored, which is what ``on_demand`` records.
            self.manager.on_demand(keys, monotonic())
        return chunk_ids

    def complete_load(self, client: ClientContext, keys: Iterable[OffloadKey]) -> None:
        """vLLM's complete_load: each key's pin is released."""
        self._release_pins(client, Counter(keys).items())

    def release_hits(self, client: ClientContext, hits: Iterable[tuple[OffloadKey, int]]) -> None:
        """Release committed keys that will not be loaded, ``count`` pins per key."""
        self._release_pins(client, hits)

    def prepare_store(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
    ) -> tuple[list[OffloadKey], list[int], list[OffloadKey]] | None:
        """vLLM's prepare_store: the keys to store, which become the client's
        writes, their chunk ids, and the keys to offer again. None when the pool
        cannot evict enough.

        When the offer does not fit, vLLM stores the keys that do, lowest
        positions first, and evicts every other evictable chunk to make room. The
        rest are the keys to offer again, which the engine offers in a later step."""
        output = self.manager.prepare_store(keys, self._req_context(client, req_id, keys, positions), trigger=_TRIGGER)
        if output is None:
            return None
        client.writes.update(output.keys_to_store)
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        return list(output.keys_to_store), output.store_spec.chunk_ids.tolist(), list(output.keys_to_retry)

    def complete_store(self, client: ClientContext, keys: Sequence[OffloadKey], success: bool) -> None:
        """vLLM's complete_store, for the keys among the client's writes."""
        written = []
        for key in keys:
            if key in client.writes:
                client.writes.remove(key)
                written.append(key)
        if written:
            self.manager.complete_store(written, _NO_REQUEST, trigger=_TRIGGER, success=success)

    def request_finished(self, client: ClientContext, req_id: str) -> None:
        client.load_chunk_ids.pop(req_id, None)
        context = client.requests.pop(req_id, None)
        if context is not None:
            self.manager.on_request_finished(context)

    def get_stats(self) -> "OffloadingConnectorStats | None":
        """vLLM's get_stats: the pool's counters since the last call. The manager
        resets the counters it reports, so a caller that does not read them lets
        them grow."""
        return self.manager.get_stats()

    def attach_client(self, client_id: str) -> ClientContext:
        """The client's context, made on its first accepted attach and kept after
        it as long as the client is attached."""
        client = self.clients.get(client_id)
        if client is None:
            client = self.clients[client_id] = ClientContext(client_id=client_id)
        return client

    def detach_client(self, client_id: str) -> None:
        """Release everything the client holds and forget it: its requests finish,
        its pins are released and its writes fail. A client that is not attached
        has nothing to release, so detaching it is a no-op."""
        client = self.clients.pop(client_id, None)
        if client is None:
            return
        for req_id in list(client.requests):
            self.request_finished(client, req_id)
        self._release_pins(client, list(client.pins.items()))
        self._fail_writes(client, list(client.writes))

    # --- Pins and writes ------------------------------------------------------

    def _req_context(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[bytes] = (),
        positions: Sequence[int | None] = (),
    ) -> ReqContext:
        """The client's context for the request, made on first use, with the
        given keys' positions recorded."""
        context = client.requests.get(req_id)
        if context is None:
            context = client.requests[req_id] = ReqContext(req_id=req_id)
        for key, position in zip(keys, positions, strict=True):
            if position is not None:
                context.set_offload_key_position(key, position)
        return context

    def _release_pins(self, client: ClientContext, counts: Iterable[tuple[bytes, int]]) -> None:
        """Release up to ``count`` of the client's pins on each key, in one call to
        the manager."""
        released: list[bytes] = []
        for key, count in counts:
            count = min(count, client.pins.get(key, 0))
            if count <= 0:
                continue
            client.pins[key] -= count
            if not client.pins[key]:
                del client.pins[key]
            released.extend([key] * count)
        if released:
            # vLLM's complete_load releases one unit of ref_cnt per key it is given.
            self.manager.complete_load(released, _NO_REQUEST)

    def _fail_writes(self, client: ClientContext, keys: list[bytes]) -> None:
        if not keys:
            return
        client.writes.difference_update(keys)
        self.manager.complete_store(keys, _NO_REQUEST, trigger=_TRIGGER, success=False)
