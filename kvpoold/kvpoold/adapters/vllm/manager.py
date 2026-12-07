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

"""``KVPooldOffloadingManager``: the engine's offloading manager, over a ``KVPooldClient`` of the pool server.

vLLM's ``OffloadingConnector`` calls it as it calls ``CPUOffloadingManager``. It
keeps no records of the pool: it translates each call into the ``KVPooldClient``'s
terms (request ids, positions, chunk ids) and the reply back into vLLM's types.
Pins, the step's commits, and serving without the pool while the server is away
are the client's (see ``kvpoold.client.client``).

The pool publishes no KV events and the manager collects no stats, so every
``StepResult`` carries none.
"""

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingInfo
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from kvpoold.api.v1 import CompletedTransfer

if TYPE_CHECKING:
    from kvpoold.adapters.vllm.spec import KVPooldOffloadingSpec

_LOOKUP_RESULTS = {
    "miss": LookupResult.MISS,
    "hit": LookupResult.HIT,
    "hit_pending": LookupResult.HIT_PENDING,
    "retry": LookupResult.RETRY,
}


class KVPooldOffloadingManager(OffloadingManager):
    def __init__(self, spec: "KVPooldOffloadingSpec") -> None:
        self._spec = spec
        self.client = spec.make_client()
        self._region = self.client.attach(rank=None)
        """The pool's region, or None when the server did not attach this engine."""

    # --- Loads ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return _LOOKUP_RESULTS[self.client.lookup(req_context.req_id, key)]

    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        # The server pins every key, or none when one is no longer readable: then
        # vLLM computes the tokens instead. The pins last until the keys are
        # loaded, the request commits again (an empty commit releases them), or
        # the step ends.
        if not self.client.commit_hits(req_context.req_id, list(keys)):
            return None
        # The pool is host shared memory.
        return dict.fromkeys(keys, CacheHitSource.HOST)

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        # vLLM cannot fail a load here, so the client raises when the server does
        # not prepare it.
        keys = list(keys)
        return CPULoadStoreSpec(self.client.prepare_load(req_context.req_id, keys, _positions(keys, req_context)))

    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        # The last manager call of schedule().
        self.client.end_step()
        # The pool has no work of its own that needs the engine to keep stepping.
        return False

    # --- Stores -----------------------------------------------------------------

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext, *, trigger: StoreTrigger
    ) -> PrepareStoreOutput | None:
        # ``trigger`` says whether the store comes after the chunk was computed or
        # before a state block is reused. The server stores either kind the same
        # way, so the manager does not send it.
        keys = list(keys)
        spec = self.client.prepare_store(req_context.req_id, keys, _positions(keys, req_context))
        if spec is None:
            return None
        return PrepareStoreOutput(
            keys_to_store=spec.keys_to_store,
            store_spec=CPULoadStoreSpec(spec.chunk_ids),
            # The server evicts for the whole node, and the connector does not
            # read this list.
            evicted_keys=[],
            keys_to_retry=spec.keys_to_retry,
        )

    # --- Completions --------------------------------------------------------------

    def on_step_end(self, context: StepEndContext) -> StepResult:
        """Send the step's finished loads and stores to the server in one notice."""
        self.client.complete_transfers(
            [
                CompletedTransfer(keys=list(t.keys), store=t.trigger is not None, success=t.success)
                for t in context.transfers
            ]
        )
        return StepResult()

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


def _positions(keys: list[OffloadKey], req_context: ReqContext) -> list[int | None]:
    """Each key's end-token position in the request: vLLM's cache policies order a request's keys by it."""
    return [req_context.get_offload_key_position(key) for key in keys]
