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
  client evicts them before this client loads them, and records the pins under
  the commit's call id. ``prepare_load`` hands some of a commit's pins to a load,
  ``complete_load`` releases a load's pins, and ``release`` releases the pins of
  a commit that no load took. The commit takes vLLM's ``prepare_load``
  pin without recording the access, and returns the chunk ids the request will
  load, which the pin keeps. The load records the access and the demand, so only
  a commit the request loads is a use of the keys.
- A write is a key with ``ref_cnt`` -1 that one client fills, from
  ``prepare_store`` until ``complete_store``, or until ``release`` fails it.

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
from kvpoold.api.v1 import StoreTrigger as APIStoreTrigger
from kvpoold.server.clients import ClientContext, Write

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import OffloadingConnectorStats

_NO_REQUEST = ReqContext(req_id="")
"""For the manager calls that take a request context and do not read it."""

_STORE_TRIGGERS: dict[APIStoreTrigger, StoreTrigger] = {
    "on_compute": StoreTrigger.ON_COMPUTE,
    "on_handoff": StoreTrigger.ON_HANDOFF,
}
"""Each trigger the protocol names, as vLLM's manager takes it."""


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

    def commit_hits(
        self, client: ClientContext, req_id: str, keys: Sequence[OffloadKey], *, commit_call_id: int
    ) -> list[int] | None:
        """Pin every key for the client if every one is readable, and return their
        chunk ids, one per key in the order of ``keys``. Nothing is pinned, and the
        result is None, when ``keys`` is empty or a key was evicted or is being
        written again since the request looked it up.

        The pins are recorded under ``commit_call_id``, the ``CommitHits``'s call
        id, which the load and the release name. A pinned chunk keeps its chunk id
        until the pin is released, so the client can read the chunks at these ids
        until then."""
        context = self._req_context(client, req_id)
        if not keys or any(self.manager.lookup(key, context) is not LookupResult.HIT for key in keys):
            return None
        # The pin only: the commit is not the request's access. The load is, and
        # its ``prepare_load`` records it, so a commit the request never loads
        # does not raise the keys' recency.
        spec = self.manager._prepare_load(keys, context, record_access=False)
        assert isinstance(spec, CPULoadStoreSpec)
        for key in keys:
            client.pins[key] = client.pins.get(key, 0) + 1
        client.commits[commit_call_id] = Counter(keys)
        return spec.chunk_ids.tolist()

    def prepare_load(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
        *,
        commit_call_id: int,
    ) -> bool:
        """Hand the commit's pins on ``keys`` to the load, and record the load as a use
        of the keys: the cache policy's access and the peers' demand.

        Return True once the pins are handed over.
        Return False, changing nothing, when the commit is unknown,
        or it pins fewer of a key than ``keys`` names it.

        ``complete_load`` releases the load's pins; the rest stay with the commit
        until ``release``. The load counts as a use, not the commit: a commit the
        request never loads is not a use."""
        commit = client.commits.get(commit_call_id)
        wanted = Counter(keys)
        if commit is None or any(commit[key] < count for key, count in wanted.items()):
            return False
        commit.subtract(wanted)
        if not +commit:
            del client.commits[commit_call_id]
        context = self._req_context(client, req_id, keys, positions)
        # As vLLM's prepare_load records it for a load.
        self.manager._record_request_cache_access(keys, context, reused_keys=keys)
        # One engine's load is a peer demand on the chunk another engine
        # stored, which is what ``on_demand`` records.
        self.manager.on_demand(keys, monotonic())
        return True

    def complete_load(self, client: ClientContext, keys: Iterable[OffloadKey]) -> None:
        """vLLM's complete_load: each key's pin is released."""
        self._release_pins(client, Counter(keys).items())

    def release(self, client: ClientContext, call_id: int) -> None:
        """Free what the client's call ``call_id`` holds: the pins of its commit that
        no load took, or the writes of its store that are not completed, whose
        chunks are freed. A call the server holds nothing for, or that it released
        already, changes nothing. Pins and writes of the client's other calls are
        kept, even on the same keys."""
        commit = client.commits.pop(call_id, None)
        if commit is not None:
            self._release_pins(client, [(key, count) for key, count in commit.items() if count > 0])
        self._fail_writes(client, [key for key, write in client.writes.items() if write.call_id == call_id])

    def prepare_store(
        self,
        client: ClientContext,
        req_id: str,
        keys: Sequence[OffloadKey],
        positions: Sequence[int | None],
        *,
        store_call_id: int,
        trigger: APIStoreTrigger,
        drain: bool = False,
    ) -> tuple[list[OffloadKey], list[int], list[OffloadKey]] | None:
        """vLLM's prepare_store: the keys to store, which become the client's
        writes, their chunk ids, and the keys to offer again. None when the pool
        cannot evict enough.

        The writes are recorded under ``store_call_id``, the ``PrepareStore``'s call
        id, which ``release`` names to free the ones ``complete_store`` did not take.

        ``trigger`` is why the engine stores the keys, which the manager is told.

        When the offer does not fit, vLLM stores the keys that do, lowest
        positions first, and evicts every other evictable chunk to make room. The
        rest are the keys to offer again, which the engine offers in a later step."""
        context = self._req_context(client, req_id, keys, positions)
        output = self.manager.prepare_store(keys, context, trigger=_STORE_TRIGGERS[trigger], drain=drain)
        if output is None:
            return None
        client.writes.update({key: Write(store_call_id, _STORE_TRIGGERS[trigger]) for key in output.keys_to_store})
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        return list(output.keys_to_store), output.store_spec.chunk_ids.tolist(), list(output.keys_to_retry)

    def complete_store(self, client: ClientContext, keys: Sequence[OffloadKey], success: bool) -> None:
        """vLLM's complete_store, for the keys among the client's writes. Each key's
        store completes under the trigger it was reserved with."""
        written: dict[StoreTrigger, list[OffloadKey]] = {}
        for key in keys:
            if key in client.writes:
                write = client.writes.pop(key)
                written.setdefault(write.trigger, []).append(key)
        for trigger, trigger_keys in written.items():
            self.manager.complete_store(trigger_keys, _NO_REQUEST, trigger=trigger, success=success)

    def request_finished(self, client: ClientContext, req_id: str) -> None:
        positions = client.requests.pop(req_id, None)
        if positions is not None:
            self.manager.on_request_finished(ReqContext(req_id=req_id, _offload_key_positions=positions))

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
        client.commits.clear()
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
        """A context for one manager call about the request, with the given keys'
        positions recorded first. vLLM's context is made per call, and the manager
        keeps the request's state by its id, so the client keeps the request's
        positions and every call's context carries them."""
        known = client.requests.setdefault(req_id, {})
        for key, position in zip(keys, positions, strict=True):
            if position is not None:
                known[key] = position
        return ReqContext(req_id=req_id, _offload_key_positions=known)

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
        """Drop the keys' writes, each failed store under the trigger it was
        reserved with."""
        failed: dict[StoreTrigger, list[OffloadKey]] = {}
        for key in keys:
            write = client.writes.pop(key)
            failed.setdefault(write.trigger, []).append(key)
        for trigger, trigger_keys in failed.items():
            self.manager.complete_store(trigger_keys, _NO_REQUEST, trigger=trigger, success=False)
