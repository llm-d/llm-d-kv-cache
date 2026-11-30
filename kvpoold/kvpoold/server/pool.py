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
  each hit, so no other client evicts it before this client loads it;
  ``release_hits`` releases the hits that were not loaded. ``prepare_load`` hands
  the pin over to vLLM's own ``prepare_load``, and ``complete_load`` releases it.
- A write is a key with ``ref_cnt`` -1 that one client fills, from
  ``prepare_store`` until ``complete_store``.

Pins and writes last until the client releases them or leaves; ``release_client``
releases a client's pins and fails its writes.

Each request a client calls about gets a vLLM ``ReqContext``, which carries the
request's state in the manager and the cache policy, and the positions of its
keys. ``request_finished`` hands it to the manager's ``on_request_finished``.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

from vllm.v1.kv_offload.base import LookupResult, ReqContext

try:
    from vllm.v1.kv_offload.base import StoreTrigger
except ImportError:  # a vLLM whose store calls take no trigger
    StoreTrigger = None
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

from kvpoold.api.v1 import OffloadKey
from kvpoold.server.clients import ClientContext

_NO_REQUEST = ReqContext(req_id="")
"""For the manager calls that take a request context and do not read it."""

_STORE_TRIGGER: dict[str, object] = {"trigger": StoreTrigger.ON_COMPUTE} if StoreTrigger is not None else {}
"""The keyword that vLLM's store calls require when its version has a store trigger.
The pool's manager does not read it, so every store passes the same one."""


class Pool:
    def __init__(
        self,
        num_chunks: int,
        cache_policy: str = "lru",
        *,
        cache_policy_module_path: str | None = None,
    ) -> None:
        self.cache_policy = cache_policy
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
        """vLLM's lookup; a hit is pinned for the client."""
        context = self._req_context(client, req_id)
        result = self.manager.lookup(key, context)
        if result is LookupResult.HIT:
            # The pin vLLM's prepare_load takes, without recording an access:
            # prepare_load records it if the request loads the key.
            # We pin to avoid eviction by other clients.
            self.manager._prepare_load([key], context, record_access=False)
            client.pins[key] = client.pins.get(key, 0) + 1
        return result

    def prepare_load(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
    ) -> list[int] | None:
        """vLLM's prepare_load: the keys' chunk ids. None when the client holds no
        pin for one of the times a key is named.

        Each lookup pin is handed over to the load: it is released in vLLM, and
        vLLM's prepare_load takes its own pin and records the access. The
        client's pins count it through the load, until ``complete_load``."""
        if any(client.pins.get(key, 0) < count for key, count in Counter(keys).items()):
            return None
        context = self._req_context(client, req_id, keys, positions)
        # Nothing evicts between these two calls: the server handles one message
        # at a time, and only prepare_store evicts.
        # We need to release the pins used for the lookup
        self.manager.complete_load(keys, _NO_REQUEST)
        spec = self.manager.prepare_load(keys, context)
        assert isinstance(spec, CPULoadStoreSpec)
        return spec.chunk_ids.tolist()

    def complete_load(self, client: ClientContext, keys: Iterable[OffloadKey]) -> None:
        """vLLM's complete_load: each key's pin is released."""
        self._release_pins(client, Counter(keys).items())

    def release_hits(self, client: ClientContext, hits: Iterable[tuple[OffloadKey, int]]) -> None:
        """Release the step's hits that were not loaded, ``count`` pins per key."""
        self._release_pins(client, hits)

    def prepare_store(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
    ) -> tuple[list[OffloadKey], list[int]] | None:
        """vLLM's prepare_store: the keys to store, which become the client's
        writes, and their chunk ids. None when no chunks are handed out."""
        output = self.manager.prepare_store(keys, self._req_context(client, req_id, keys, positions), **_STORE_TRIGGER)
        # Only vLLM's get_stats() clears this, and the records never call it, so
        # without this it grows with every store.
        self.manager.allocation_sizes_in_current_batch.clear()
        if output is None:
            return None
        client.writes.update(output.keys_to_store)
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        return list(output.keys_to_store), output.store_spec.chunk_ids.tolist()

    def complete_store(self, client: ClientContext, keys: Sequence[OffloadKey], success: bool) -> None:
        """vLLM's complete_store, for the keys among the client's writes."""
        written = []
        for key in keys:
            if key in client.writes:
                client.writes.remove(key)
                written.append(key)
        if written:
            self.manager.complete_store(written, _NO_REQUEST, success=success, **_STORE_TRIGGER)

    def request_finished(self, client: ClientContext, req_id: str) -> None:
        context = client.requests.pop(req_id, None)
        if context is not None:
            self.manager.on_request_finished(context)

    def release_client(self, client: ClientContext) -> None:
        """Release everything the client holds and forget it: its requests finish,
        its pins are released and its writes fail."""
        for req_id in list(client.requests):
            self.request_finished(client, req_id)
        self._release_pins(client, list(client.pins.items()))
        self._fail_writes(client, list(client.writes))
        del self.clients[client.client_id]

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
        self.manager.complete_store(keys, _NO_REQUEST, success=False, **_STORE_TRIGGER)
