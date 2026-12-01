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

"""``PoolOffloadingManager``: the engine's offloading manager, over a ``KVPooldClient`` of the pool server.

vLLM's ``OffloadingConnector`` calls it as it calls ``CPUOffloadingManager``. It
keeps no records of the pool: it translates each call into the ``KVPooldClient``'s
terms (request ids, positions, chunk ids) and the reply back into vLLM's types.
Pins, the step's hits, and serving without the pool while the server is away
are the client's (see ``kvpoold.client.client``).

The pool publishes no KV events (For this phase), so ``take_events`` yields none.
"""

from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingInfo
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from kvpoold.adapters.vllm.spec import PoolOffloadingSpec

_LOOKUP_RESULTS = {"miss": LookupResult.MISS, "hit": LookupResult.HIT, "hit_pending": LookupResult.HIT_PENDING}


class PoolOffloadingManager(OffloadingManager):
    def __init__(self, spec: "PoolOffloadingSpec") -> None:
        self._spec = spec
        self.client = spec.make_client()
        self._region = self.client.attach(rank=None)
        """The pool's region, or None when the server did not attach this engine."""

    # --- Loads ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return _LOOKUP_RESULTS[self.client.lookup(req_context.req_id, key)]

    def get_load_source(self, key: OffloadKey, req_context: ReqContext) -> CacheHitSource:
        # The pool is host shared memory.
        return CacheHitSource.HOST

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        # vLLM cannot fail a load here, so the client raises when the server does
        # not prepare it.
        keys = list(keys)
        return CPULoadStoreSpec(self.client.prepare_load(req_context.req_id, keys, _positions(keys, req_context)))

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        self.client.complete_load(list(keys))

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        # The step's last manager call.
        self.client.end_step()

    # --- Stores -----------------------------------------------------------------

    # vLLM versions with a StoreTrigger pass ``trigger`` to both store calls: whether
    # the store comes after the chunk was computed or before a state block is reused.
    # The server stores either kind the same way, so the manager ignores it. Other
    # versions pass none, hence the default.

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext, *, trigger: object = None
    ) -> PrepareStoreOutput | None:
        keys = list(keys)
        stored = self.client.prepare_store(req_context.req_id, keys, _positions(keys, req_context))
        if stored is None:
            return None
        keys_to_store, chunk_ids = stored
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=CPULoadStoreSpec(chunk_ids),
            # The server evicts for the whole node, and the connector does not
            # read this list.
            evicted_keys=[],
        )

    def complete_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext, success: bool = True, *, trigger: object = None
    ) -> None:
        self.client.complete_store(keys, success)

    # --- Requests and lifetime ----------------------------------------------------

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self.client.request_finished(req_context.req_id)

    def shutdown(self) -> None:
        # The connector calls shutdown() after the workers have stopped, so no
        # copy is still running when the client's Leave releases the engine's
        # pins and in-flight stores.
        self.client.close()

    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """The labels of vLLM's CPU tier, filled with the pool's chunk count and chunk size."""
        if self._region is None:
            return super().config_info()
        info = CPUOffloadingInfo.from_config(
            self._spec.config, self._region.num_chunks, self._region.kv_bytes_per_chunk
        )
        return [info.as_config_info()]

    def take_events(self) -> Iterable[OffloadingEvent]:
        # The pool publishes no KV events, so the connector's tracker has none to
        # translate.
        return ()


def _positions(keys: list[OffloadKey], req_context: ReqContext) -> list[int | None]:
    """Each key's end-token position in the request: vLLM's cache policies order a request's keys by it."""
    return [req_context.get_offload_key_position(key) for key in keys]
