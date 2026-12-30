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

"""Calls a fake engine's scheduler makes, for the end-to-end tests."""

from collections.abc import Callable

from kvpoold.api.v1 import (
    AttachOk,
    CommitHits,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    Lookup,
    PrepareStore,
    StoreSpec,
)

from .fake_engine import FakeEngineProcess, key


class Clock:
    """A clock the tests move by hand."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


BARRIER_KEY = b"\xff" * 36
"""A key no test stores, so the lookup of it is a miss that changes no pin."""


def barrier(process: FakeEngineProcess) -> None:
    """Return once the server has handled everything this process sent before.

    ZMQ orders messages only within one socket. A reply on this socket means the
    server has handled the earlier notices, so what the test reads from the
    server's records next, or what another engine's lookup finds, includes them.
    """
    process.call(Lookup, req_id="barrier", key=BARRIER_KEY)


def attach_scheduler(
    make: Callable[[str], FakeEngineProcess],
    address: str,
    client_id: str = "engine-a",
    *,
    with_worker: bool = False,
    **fields,
) -> FakeEngineProcess:
    """Attach an engine's scheduler, after its GPU worker if ``with_worker``: only
    the instance that creates the pool needs a worker first. ``make`` makes a
    process connected to ``address``; ``fields`` replace the fields of the attach."""
    if with_worker:
        assert isinstance(make(address).attach(client_id, rank=0, **fields), AttachOk)
    scheduler = make(address)
    assert isinstance(scheduler.attach(client_id, rank=None, **fields), AttachOk)
    return scheduler


def store(process: FakeEngineProcess, req_id: str, ids: list[int], trigger: str = "on_compute") -> StoreSpec:
    """Store the keys and send their completion."""
    reply = process.call(
        PrepareStore, req_id=req_id, keys=[key(i) for i in ids], positions=[None] * len(ids), trigger=trigger
    )
    assert isinstance(reply, StoreSpec)
    process.send(
        CompleteTransfers(
            transfers=[CompletedTransfer(keys=reply.keys_to_store, store=True, success=True, call_id=reply.call_id)]
        )
    )
    # So another engine's lookup that follows sees the chunk as stored, not pending.
    barrier(process)
    return reply


def lookup(process: FakeEngineProcess, req_id: str, i: int) -> str:
    return process.call(Lookup, req_id=req_id, key=key(i)).result


def commit(process: FakeEngineProcess, req_id: str, ids: list[int]) -> Committed | None:
    """Commit the request to loading the keys; the server's reply when it pinned
    them, None when it did not."""
    reply = process.call(CommitHits, req_id=req_id, keys=[key(i) for i in ids])
    return reply if isinstance(reply, Committed) else None
