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

"""``KVPooldClient`` against a scripted pool server: a ROUTER that answers each request
with what the test's handler returns and records every message it gets."""

import threading
import time
from collections.abc import Callable

import msgspec
import pytest
import zmq

from kvpoold.api.v1 import (
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    CommitHits,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    FromServer,
    Leave,
    Lookup,
    LookupOk,
    LookupResult,
    NoSpace,
    NotCommitted,
    OffloadKey,
    PrepareLoad,
    PrepareStore,
    Refused,
    ReleaseHits,
    Request,
    RequestFinished,
    ShmFileRegion,
    StoreSpec,
    ToServer,
    UnknownClient,
)
from kvpoold.client import KVPooldClient, Session

KV_BYTES_PER_CHUNK = 1 << 20
REGION = ShmFileRegion(
    region_id=b"r", num_chunks=4, kv_bytes_per_chunk=KV_BYTES_PER_CHUNK, segments=[("/x", 0, 4 << 20)]
)
KEY_A = b"a" * 36
KEY_B = b"b" * 36


def serve_everything(message: Request) -> FromServer:
    """A server that accepts every attach, hits every lookup, commits every commit
    and stores every key."""
    match message:
        case Attach():
            return AttachOk(call_id=message.call_id, region=REGION)
        case Lookup():
            return LookupOk(call_id=message.call_id, result="hit")
        case CommitHits():
            return Committed(call_id=message.call_id, chunk_ids=list(range(len(message.keys))))
        case PrepareStore():
            return StoreSpec(
                call_id=message.call_id,
                keys_to_store=message.keys,
                chunk_ids=list(range(len(message.keys))),
                keys_to_retry=[],
            )
    raise AssertionError(f"unexpected {message!r}")


class FakeServer:
    def __init__(self, address: str) -> None:
        self.handler: Callable[[Request], FromServer | None] = serve_everything
        """Returns the reply to a request, or None to leave it unanswered."""
        self.received: list[ToServer] = []
        self._ctx = zmq.Context()
        try:
            self._router = self._ctx.socket(zmq.ROUTER)
            self._router.setsockopt(zmq.LINGER, 0)
            self._router.bind(address)
        except Exception:
            self._ctx.destroy(linger=0)
            raise
        self._decoder = msgspec.msgpack.Decoder(ToServer)
        self._encoder = msgspec.msgpack.Encoder()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            if not self._router.poll(1, zmq.POLLIN):
                continue
            identity, _, payload = self._router.recv_multipart()
            message = self._decoder.decode(payload)
            self.received.append(message)
            if isinstance(message, Request):
                reply = self.handler(message)
                if reply is not None:
                    self._router.send_multipart([identity, b"", self._encoder.encode(reply)])

    def sent(self, message_type: type) -> list:
        """The messages of ``message_type`` received so far."""
        return [m for m in self.received if isinstance(m, message_type)]

    def of_type(self, message_type: type, timeout_s: float = 5.0) -> list:
        """The messages of ``message_type`` received so far, waiting up to
        ``timeout_s`` for the first."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            found = self.sent(message_type)
            if found:
                return found
            time.sleep(0.01)
        return []

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._ctx.destroy(linger=0)


@pytest.fixture
def address(tmp_path) -> str:
    return f"ipc://{tmp_path}/pool.sock"


@pytest.fixture
def server(address):
    server = FakeServer(address)
    yield server
    server.close()


@pytest.fixture
def make_client(address):
    made: list[KVPooldClient] = []

    def make(attach_timeout_ms: int = 2000, call_timeout_ms: int = 200, submit_timeout_ms: int = 5000) -> KVPooldClient:
        client = KVPooldClient(
            address,
            "engine-a",
            KV_BYTES_PER_CHUNK,
            attach_timeout_ms=attach_timeout_ms,
            call_timeout_ms=call_timeout_ms,
            submit_timeout_ms=submit_timeout_ms,
        )
        made.append(client)
        return client

    yield make
    for client in made:
        client.close()


@pytest.fixture
def scheduler(server, make_client) -> KVPooldClient:
    client = make_client()
    assert client.attach(rank=None) == REGION
    return client


# --- Attach -----------------------------------------------------------------------


def test_attach_sends_the_engine_id_rank_version_and_chunk_size(server, make_client):
    make_client().attach(rank=3)
    [attach] = server.of_type(Attach)
    assert (attach.client_id, attach.rank, attach.version, attach.kv_bytes_per_chunk) == (
        "engine-a",
        3,
        PROTOCOL_VERSION,
        KV_BYTES_PER_CHUNK,
    )


def test_a_worker_gets_the_region_and_is_not_an_attached_scheduler(server, make_client):
    client = make_client()
    assert client.attach(rank=0) == REGION
    assert not client.attached


def test_a_scheduler_is_attached_after_its_attach_is_accepted(scheduler):
    assert scheduler.attached


def test_a_refused_attach_returns_none_and_leaves_the_client_detached(server, make_client):
    server.handler = lambda m: Refused(call_id=m.call_id, reason="no")
    client = make_client()
    assert client.attach(rank=None) is None
    assert not client.attached


def test_an_attach_with_no_server_returns_none_once_its_timeout_ends(make_client):
    client = make_client(attach_timeout_ms=20)
    assert client.attach(rank=None) is None
    assert not client.attached


# --- Loads ------------------------------------------------------------------------


def settle(client: KVPooldClient, req_id: str, key: OffloadKey, timeout_s: float = 5.0) -> LookupResult:
    """The key's answer once the server has given one, looking it up again as the
    replies arrive. The caller has ended the step that batched the key."""
    deadline = time.monotonic() + timeout_s
    while (result := client.lookup(req_id, key)) == "retry" and time.monotonic() < deadline:
        time.sleep(0.01)
    return result


def test_a_detached_client_misses_without_asking_the_server(server, make_client):
    client = make_client()
    assert client.lookup("req-1", KEY_A) == "miss"
    client.attach(rank=0)  # a round trip on the same socket, after the lookup would have gone out
    assert server.sent(Lookup) == []


def test_a_lookup_retries_until_its_reply_arrives(server, scheduler):
    assert scheduler.lookup("req-1", KEY_A) == "retry"
    [lookup] = server.of_type(Lookup)
    assert (lookup.req_id, lookup.key) == ("req-1", KEY_A)
    assert settle(scheduler, "req-1", KEY_A) == "hit"


def test_a_key_is_asked_about_once_however_many_times_it_is_looked_up(server, scheduler):
    for _ in range(5):
        assert scheduler.lookup("req-1", KEY_A) == "retry"
    assert settle(scheduler, "req-1", KEY_A) == "hit"
    for _ in range(5):
        assert scheduler.lookup("req-1", KEY_A) == "hit"
    scheduler.end_step()
    assert scheduler.lookup("req-1", KEY_A) == "hit"
    assert len(server.sent(Lookup)) == 1


def test_a_hit_pending_key_is_asked_about_again(server, scheduler):
    server.handler = lambda m: (
        LookupOk(call_id=m.call_id, result="hit_pending") if isinstance(m, Lookup) else serve_everything(m)
    )
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"
    server.handler = serve_everything
    assert settle(scheduler, "req-1", KEY_A) == "hit"
    assert len(server.sent(Lookup)) == 2


def test_a_finished_request_forgets_its_lookups(server, scheduler):
    assert settle(scheduler, "req-1", KEY_A) == "hit"
    scheduler.request_finished("req-1")
    assert scheduler.lookup("req-1", KEY_A) == "retry"
    assert settle(scheduler, "req-1", KEY_A) == "hit"
    assert len(server.sent(Lookup)) == 2


def test_a_reply_that_arrives_after_its_request_finished_is_dropped(server, scheduler):
    assert scheduler.lookup("req-1", KEY_A) == "retry"
    server.of_type(Lookup)
    time.sleep(0.1)  # the reply is in the client's socket, not taken yet
    scheduler.request_finished("req-1")
    assert settle(scheduler, "req-2", KEY_B) == "hit"  # takes req-1's reply too
    assert scheduler.lookup("req-1", KEY_A) == "retry"


@pytest.mark.parametrize(
    "reply", [lambda m: UnknownClient(call_id=m.call_id), lambda m: None], ids=["unknown-client", "timeout"]
)
def test_lookups_that_detach_together_miss(server, make_client, reply):
    client = make_client(submit_timeout_ms=200)
    assert client.attach(rank=None) == REGION
    server.handler = lambda m: reply(m) if isinstance(m, Lookup) else serve_everything(m)
    assert client.lookup("req-1", KEY_A) == "retry"
    assert client.lookup("req-1", KEY_B) == "retry"
    assert settle(client, "req-1", KEY_A) == "miss"
    assert not client.attached
    assert client.lookup("req-1", KEY_B) == "miss"


def test_lookups_release_nothing_at_the_end_of_the_step(server, scheduler):
    scheduler.lookup("req-1", KEY_A)
    scheduler.end_step()
    assert settle(scheduler, "req-1", KEY_A) == "hit"
    scheduler.end_step()
    scheduler.request_finished("req-1")
    server.of_type(RequestFinished)  # sent after any ReleaseHits, on the same socket
    assert server.sent(ReleaseHits) == []


def test_committed_keys_not_loaded_are_released_at_the_end_of_the_step(server, scheduler):
    assert scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    assert scheduler.commit_hits("req-2", [KEY_A])
    assert scheduler.prepare_load("req-1", [KEY_B], [16]) == [1]
    scheduler.end_step()
    [release] = server.of_type(ReleaseHits)
    assert release.hits == [(KEY_A, 2)]


def test_a_step_with_every_committed_key_loaded_releases_nothing(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A])
    scheduler.prepare_load("req-1", [KEY_A], [None])
    scheduler.end_step()
    scheduler.complete_transfers([CompletedTransfer(keys=[KEY_A], store=False, success=True)])
    server.of_type(CompleteTransfers)  # sent after any ReleaseHits, on the same socket
    assert server.sent(ReleaseHits) == []


def test_a_commit_sends_the_request_and_its_keys(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    [commit] = server.of_type(CommitHits)
    assert (commit.req_id, commit.keys) == ("req-1", [KEY_A, KEY_B])


def test_a_commit_the_server_does_not_pin_pins_nothing(server, scheduler):
    server.handler = lambda m: NotCommitted(call_id=m.call_id)
    assert not scheduler.commit_hits("req-1", [KEY_A])
    assert scheduler.attached
    with pytest.raises(AssertionError, match="was not committed"):
        scheduler.prepare_load("req-1", [KEY_A], [None])


def test_an_empty_commit_releases_the_requests_commit_at_once(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A])
    assert not scheduler.commit_hits("req-1", [])
    [release] = server.of_type(ReleaseHits)
    assert release.hits == [(KEY_A, 1)]
    assert len(server.sent(CommitHits)) == 1  # the empty one is not sent

    scheduler.end_step()
    scheduler.request_finished("req-1")
    server.of_type(RequestFinished)
    assert len(server.sent(ReleaseHits)) == 1


def test_a_new_commit_releases_the_earlier_one_after_pinning(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A])
    scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    [release] = server.of_type(ReleaseHits)
    assert release.hits == [(KEY_A, 1)]
    # The second commit reached the server before the release, so KEY_A stayed pinned.
    order = [type(m) for m in server.received if isinstance(m, CommitHits | ReleaseHits)]
    assert order == [CommitHits, CommitHits, ReleaseHits]


def test_a_detached_client_commits_nothing(server, make_client):
    client = make_client()
    assert not client.commit_hits("req-1", [KEY_A])
    client.attach(rank=0)  # a round trip on the same socket, after the commit would have gone out
    assert server.sent(CommitHits) == []


def test_a_load_of_a_key_the_request_did_not_commit_is_a_bug(scheduler):
    scheduler.lookup("req-1", KEY_A)  # a lookup is not a commit
    scheduler.commit_hits("req-2", [KEY_A])  # nor is another request's commit
    with pytest.raises(AssertionError, match="was not committed by req-1"):
        scheduler.prepare_load("req-1", [KEY_A], [None])


def test_a_load_returns_the_chunk_ids_of_its_commit_without_waiting_for_the_server(server, scheduler):
    server.handler = lambda m: Committed(call_id=m.call_id, chunk_ids=[7, 3])
    scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    server.handler = lambda m: None  # the server answers nothing from now on
    assert scheduler.prepare_load("req-1", [KEY_B, KEY_A], [None, None]) == [3, 7]
    assert server.of_type(PrepareLoad)
    assert scheduler.attached


def test_a_new_commit_replaces_the_chunk_ids_of_the_earlier_one(server, scheduler):
    server.handler = lambda m: Committed(call_id=m.call_id, chunk_ids=[7])
    scheduler.commit_hits("req-1", [KEY_A])
    server.handler = lambda m: Committed(call_id=m.call_id, chunk_ids=[2])
    scheduler.commit_hits("req-1", [KEY_A])
    assert scheduler.prepare_load("req-1", [KEY_A], [None]) == [2]


def test_a_load_raises_when_the_client_has_detached(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A])
    server.handler = lambda m: UnknownClient(call_id=m.call_id)
    assert scheduler.prepare_store("req-1", [KEY_B], [None]) is None  # the server lost the engine
    assert not scheduler.attached
    with pytest.raises(RuntimeError, match="the load cannot go on"):
        scheduler.prepare_load("req-1", [KEY_A], [None])


def test_prepare_load_sends_the_keys_with_their_positions(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    scheduler.prepare_load("req-1", [KEY_A, KEY_B], [16, None])
    [load] = server.of_type(PrepareLoad)
    assert (load.req_id, load.keys, load.positions) == ("req-1", [KEY_A, KEY_B], [16, None])


# --- Stores -----------------------------------------------------------------------


def test_prepare_store_returns_the_keys_to_store_their_chunks_and_the_keys_to_retry(server, scheduler):
    server.handler = lambda m: StoreSpec(call_id=m.call_id, keys_to_store=[KEY_A], chunk_ids=[3], keys_to_retry=[KEY_B])
    spec = scheduler.prepare_store("req-1", [KEY_A, KEY_B], [16, 32])
    assert spec is not None
    assert (spec.keys_to_store, spec.chunk_ids, spec.keys_to_retry) == ([KEY_A], [3], [KEY_B])


def test_a_store_without_space_is_skipped(server, scheduler):
    server.handler = lambda m: NoSpace(call_id=m.call_id)
    assert scheduler.prepare_store("req-1", [KEY_A], [16]) is None
    assert scheduler.attached


def test_a_detached_client_skips_every_store(server, make_client):
    client = make_client()
    assert client.prepare_store("req-1", [KEY_A], [16]) is None
    client.attach(rank=0)  # a round trip on the same socket, after the store would have gone out
    assert server.sent(PrepareStore) == []


def test_a_steps_transfers_go_in_one_notice_in_order(server, scheduler):
    transfers = [
        CompletedTransfer(keys=[KEY_A], store=True, success=False),
        CompletedTransfer(keys=[KEY_B], store=False, success=True),
    ]
    scheduler.complete_transfers(transfers)
    scheduler.request_finished("req-1")
    [notice] = server.of_type(CompleteTransfers)
    assert notice.transfers == transfers
    [finished] = server.of_type(RequestFinished)
    assert finished.req_id == "req-1"


def test_no_transfers_send_no_notice(server, scheduler):
    scheduler.complete_transfers([])
    scheduler.request_finished("req-1")
    server.of_type(RequestFinished)  # sent after any CompleteTransfers, on the same socket
    assert server.sent(CompleteTransfers) == []


# --- Detaching -------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer, submit_timeout_ms",
    [
        (lambda m: UnknownClient(call_id=m.call_id), 5000),
        (lambda m: None, 20),  # waits out the submit deadline, so a short one
    ],
    ids=["unknown client", "no answer"],
)
def test_a_server_that_lost_the_engine_detaches_the_client(server, make_client, answer, submit_timeout_ms):
    client = make_client(submit_timeout_ms=submit_timeout_ms)
    assert client.attach(rank=None) == REGION
    server.handler = answer
    client.lookup("req-1", KEY_A)
    client.end_step()
    server.of_type(Lookup)  # the request has gone out
    # The answer is read by a later lookup, of the key or of another.
    assert settle(client, "req-1", KEY_A) == "miss"
    assert not client.attached


def test_a_client_whose_server_is_gone_misses_and_skips_stores_without_waiting(scheduler, monkeypatch):
    monkeypatch.setattr(Session, "connected", lambda self, timeout_ms=0: False)  # no server connected
    start = time.monotonic()
    assert scheduler.lookup("req-1", KEY_A) == "miss"
    assert not scheduler.attached
    assert scheduler.prepare_store("req-1", [KEY_A], [16]) is None
    assert time.monotonic() - start < 0.2  # the call timeout


def test_a_detached_client_stays_detached_when_the_server_is_back(server, scheduler):
    server.handler = lambda m: UnknownClient(call_id=m.call_id)
    scheduler.lookup("req-1", KEY_A)
    scheduler.end_step()
    assert settle(scheduler, "req-1", KEY_A) == "miss"
    server.handler = serve_everything
    assert not scheduler.attached
    assert scheduler.lookup("req-2", KEY_A) == "miss"
    assert scheduler.prepare_store("req-2", [KEY_A], [16]) is None
    assert len(server.of_type(Attach)) == 1


def test_a_detached_client_still_releases_the_steps_commits(server, scheduler):
    assert scheduler.commit_hits("req-1", [KEY_A])
    server.handler = lambda m: UnknownClient(call_id=m.call_id)
    scheduler.lookup("req-2", KEY_B)
    scheduler.end_step()
    assert settle(scheduler, "req-2", KEY_B) == "miss"
    assert not scheduler.attached
    [release] = server.of_type(ReleaseHits)
    assert release.hits == [(KEY_A, 1)]


# --- Close ------------------------------------------------------------------------


def test_closing_an_attached_scheduler_sends_leave(server, scheduler):
    scheduler.close()
    assert len(server.of_type(Leave)) == 1


@pytest.mark.parametrize(
    "answer, submit_timeout_ms",
    [
        (lambda m: UnknownClient(call_id=m.call_id), 5000),
        (lambda m: None, 20),  # waits out the submit deadline, so a short one
    ],
    ids=["unknown client", "no answer"],
)
def test_closing_a_detached_scheduler_still_sends_leave(server, make_client, answer, submit_timeout_ms):
    # A request that timed out may have been served anyway; Leave releases what it took.
    client = make_client(submit_timeout_ms=submit_timeout_ms)
    assert client.attach(rank=None) == REGION
    server.handler = answer
    client.lookup("req-1", KEY_A)
    client.end_step()
    server.of_type(Lookup)  # the request has gone out
    settle(client, "req-1", KEY_A)
    assert not client.attached

    client.close()

    assert len(server.of_type(Leave)) == 1


def test_closing_a_scheduler_whose_attach_was_refused_sends_no_leave(server, make_client):
    client = make_client()
    server.handler = lambda m: Refused(call_id=m.call_id, reason="no worker yet")
    assert client.attach(rank=None) is None
    client.close()
    assert server.of_type(Leave, timeout_s=0.3) == []


def test_closing_a_worker_sends_no_leave(server, make_client):
    client = make_client()
    client.attach(rank=0)
    client.close()
    assert server.of_type(Leave, timeout_s=0.3) == []
