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

import logging
import threading
import time
from collections import deque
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
    Draining,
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
    Probe,
    Reclaim,
    Refused,
    Release,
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
        self.address = address
        """The endpoint this server is bound to."""
        self.handler: Callable[[Request], FromServer | None] = serve_everything
        """Returns the reply to a request, or None to leave it unanswered."""
        self.received: list[ToServer] = []
        self._peer: bytes | None = None
        """The client's routing id, once it has sent something."""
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
        self._to_send: deque[tuple[bytes, FromServer]] = deque()
        """Messages for the _serve thread to send: the router belongs to that thread
        alone, and ZMQ sockets are not shared across threads."""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            if not self._router.poll(1, zmq.POLLIN):
                self._flush()
                continue
            identity, _, payload = self._router.recv_multipart()
            self._peer = identity
            message = self._decoder.decode(payload)
            self.received.append(message)
            if isinstance(message, Request):
                reply = self.handler(message)
                # What start() queued while the handler ran goes ahead of the reply:
                # a handler that calls start() sends it before answering the request.
                self._flush()
                if reply is not None:
                    self._router.send_multipart([identity, b"", self._encoder.encode(reply)])
            self._flush()

    def _flush(self) -> None:
        """Send the messages ``start`` queued, on this, the router's own thread."""
        while self._to_send:
            identity, message = self._to_send.popleft()
            self._router.send_multipart([identity, b"", self._encoder.encode(message)])

    def start(self, message: FromServer) -> None:
        """Send a message the server starts, rather than one replying to a request."""
        assert self._peer is not None, "the client has sent nothing yet"
        self._to_send.append((self._peer, message))

    def sent(self, message_type: type) -> list:
        """The messages of ``message_type`` received so far."""
        return [m for m in self.received if isinstance(m, message_type)]

    def of_type(self, message_type: type, timeout_s: float = 5.0, count: int = 1) -> list:
        """The messages of ``message_type`` received so far, waiting up to
        ``timeout_s`` for the first ``count``."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            found = self.sent(message_type)
            if len(found) >= count:
                return found
            time.sleep(0.01)
        return []

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._ctx.destroy(linger=0)
        self._router.close(linger=0)


@pytest.fixture
def address(tmp_path) -> str:
    return f"ipc://{tmp_path}/pool.sock"


@pytest.fixture
def server(address):
    server = FakeServer(address)
    yield server
    server.close()


@pytest.fixture
def restartable_server(address):
    """A scripted server the test may stop and start again on the same address,
    as a restarted pool server on the same region directory does."""
    running: list[FakeServer] = []

    def start(**fields) -> FakeServer:
        server = FakeServer(address)
        running.append(server)
        return server

    yield start
    for server in running:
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


def test_the_attach_names_the_session_that_is_also_the_routing_id(server, make_client):
    """The server knows a session by its routing id, so a connection that drops and
    comes back is still the same session."""
    make_client().attach(rank=None)
    [attach] = server.of_type(Attach)
    assert attach.session_id, "a session has an id"
    assert server._peer == attach.session_id.encode(), "and it is the routing id"


def test_each_client_has_its_own_session(server, make_client):
    make_client().attach(rank=None)
    make_client().attach(rank=None)
    first, second = server.of_type(Attach, count=2)
    assert first.session_id != second.session_id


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


def pin(client: KVPooldClient, req_id: str, keys: list[OffloadKey]) -> None:
    """Commit the request to the keys as vLLM does: commit, wait for the reply, and
    commit again, which the reply answers."""
    assert client.commit_hits(req_id, keys)
    roundtrip(client)
    assert client.commit_hits(req_id, keys)


def test_a_lookup_retries_until_its_reply_arrives(server, scheduler):
    assert scheduler.lookup("req-1", KEY_A) == "retry"
    [lookup] = server.of_type(Lookup)
    assert (lookup.req_id, lookup.key) == ("req-1", KEY_A)
    # Readable on the server, and not pinned by the request's commit yet.
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"


def test_a_key_is_asked_about_once_however_many_times_it_is_looked_up(server, scheduler):
    for _ in range(5):
        assert scheduler.lookup("req-1", KEY_A) == "retry"
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"
    for _ in range(5):
        assert scheduler.lookup("req-1", KEY_A) == "hit_pending"
    scheduler.end_step([])
    assert scheduler.lookup("req-1", KEY_A) == "hit_pending"
    assert len(server.sent(Lookup)) == 1


def test_a_key_the_server_has_as_pending_is_asked_about_again(server, scheduler):
    server.handler = lambda m: (
        LookupOk(call_id=m.call_id, result="hit_pending") if isinstance(m, Lookup) else serve_everything(m)
    )
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"
    server.handler = serve_everything
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"
    assert len(server.sent(Lookup)) == 2


def test_a_finished_request_forgets_its_lookups(server, scheduler):
    settle(scheduler, "req-1", KEY_A)
    scheduler.request_finished("req-1")
    assert scheduler.lookup("req-1", KEY_A) == "retry"
    settle(scheduler, "req-1", KEY_A)
    assert len(server.sent(Lookup)) == 2


def test_a_reply_that_arrives_after_its_request_finished_is_dropped(server, scheduler):
    assert scheduler.lookup("req-1", KEY_A) == "retry"
    server.of_type(Lookup)
    time.sleep(0.1)  # the reply is in the client's socket, not taken yet
    scheduler.request_finished("req-1")
    assert settle(scheduler, "req-2", KEY_B) == "hit_pending"  # takes req-1's reply too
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


def test_lookups_release_nothing(server, scheduler):
    scheduler.lookup("req-1", KEY_A)
    scheduler.end_step([])
    settle(scheduler, "req-1", KEY_A)
    scheduler.end_step([])
    scheduler.request_finished("req-1")
    server.of_type(RequestFinished)  # sent after any Release, on the same socket
    assert server.sent(Release) == []


# --- Commits ------------------------------------------------------------------------


def test_a_commit_is_taken_at_once_and_its_keys_hit_once_its_reply_pins_them(server, scheduler):
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"
    assert scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    roundtrip(scheduler)
    [commit] = server.sent(CommitHits)
    assert (commit.req_id, commit.keys) == ("req-1", [KEY_A, KEY_B])

    assert scheduler.lookup("req-1", KEY_A) == "hit"
    # Committed again to the same keys, the reply answers without another commit.
    assert scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    assert len(server.sent(CommitHits)) == 1


def test_a_commit_before_its_reply_is_taken_again_without_sending_again(server, scheduler):
    server.handler = lambda m: None if isinstance(m, CommitHits) else serve_everything(m)
    settle(scheduler, "req-1", KEY_A)
    assert scheduler.commit_hits("req-1", [KEY_A])
    assert scheduler.commit_hits("req-1", [KEY_A])
    roundtrip(scheduler)
    assert len(server.sent(CommitHits)) == 1
    assert scheduler.lookup("req-1", KEY_A) == "hit_pending"


def test_a_commit_to_fewer_keys_than_one_waiting_for_its_reply_is_taken_without_sending(server, scheduler):
    server.handler = lambda m: None if isinstance(m, CommitHits) else serve_everything(m)
    assert scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    assert scheduler.commit_hits("req-1", [KEY_A])
    roundtrip(scheduler)
    assert len(server.sent(CommitHits)) == 1
    assert server.sent(Release) == []


def test_a_commit_the_server_does_not_pin_is_refused_on_the_next_commit(server, scheduler):
    server.handler = lambda m: NotCommitted(call_id=m.call_id) if isinstance(m, CommitHits) else serve_everything(m)
    settle(scheduler, "req-1", KEY_A)
    assert scheduler.commit_hits("req-1", [KEY_A])
    roundtrip(scheduler)

    assert not scheduler.commit_hits("req-1", [KEY_A])
    assert scheduler.lookup("req-1", KEY_A) == "hit_pending"
    assert scheduler.attached
    assert scheduler.prepare_load("req-1", [KEY_A], [None]) is None
    # The server pinned nothing, so nothing is released.
    scheduler.end_step(["req-1"])
    scheduler.request_finished("req-1")
    server.of_type(RequestFinished)
    assert server.sent(Release) == []


def test_a_commit_to_keys_its_pinned_commit_holds_is_answered_from_it(server, scheduler):
    pin(scheduler, "req-1", [KEY_A, KEY_B])
    assert scheduler.commit_hits("req-1", [KEY_A])
    assert len(server.sent(CommitHits)) == 1


def test_an_empty_commit_releases_the_requests_commit_at_once(server, scheduler):
    pin(scheduler, "req-1", [KEY_A])
    [commit] = server.sent(CommitHits)
    assert not scheduler.commit_hits("req-1", [])
    [release] = server.of_type(Release)
    assert release.call_id == commit.call_id
    assert len(server.sent(CommitHits)) == 1  # the empty one is not sent


def test_a_commit_to_other_keys_releases_the_earlier_one_after_sending(server, scheduler):
    scheduler.commit_hits("req-1", [KEY_A])
    scheduler.commit_hits("req-1", [KEY_A, KEY_B])
    [first, _] = server.of_type(CommitHits, count=2)
    [release] = server.of_type(Release)
    assert release.call_id == first.call_id
    # The second commit reached the server before the release, so KEY_A stayed pinned.
    order = [type(m) for m in server.received if isinstance(m, CommitHits | Release)]
    assert order == [CommitHits, CommitHits, Release]


@pytest.mark.parametrize("how", ["finished", "preempted"])
def test_a_commit_is_released_when_its_request_finishes_or_is_preempted_even_before_its_reply(server, scheduler, how):
    server.handler = lambda m: None if isinstance(m, CommitHits) else serve_everything(m)
    scheduler.commit_hits("req-1", [KEY_A])
    [commit] = server.of_type(CommitHits)
    if how == "finished":
        scheduler.request_finished("req-1")
    else:
        scheduler.release_preempted(["req-1"])
    [release] = server.of_type(Release)
    assert release.call_id == commit.call_id


def test_a_detached_client_commits_nothing(server, make_client):
    client = make_client()
    assert not client.commit_hits("req-1", [KEY_A])
    client.attach(rank=0)  # a round trip on the same socket, after the commit would have gone out
    assert server.sent(CommitHits) == []


# --- Loads ----------------------------------------------------------------------------


def test_a_load_returns_its_commits_chunk_ids_and_names_the_commit(server, scheduler):
    server.handler = lambda m: (
        Committed(call_id=m.call_id, chunk_ids=[7, 3]) if isinstance(m, CommitHits) else serve_everything(m)
    )
    pin(scheduler, "req-1", [KEY_A, KEY_B])
    [commit] = server.sent(CommitHits)
    server.handler = lambda m: None  # the load waits for nothing

    assert scheduler.prepare_load("req-1", [KEY_B, KEY_A], [None, 16]) == [3, 7]

    [load] = server.of_type(PrepareLoad)
    assert (load.req_id, load.keys, load.positions, load.commit_call_id) == (
        "req-1",
        [KEY_B, KEY_A],
        [None, 16],
        commit.call_id,
    )
    assert scheduler.attached


def test_a_load_of_a_key_the_request_did_not_commit_is_a_bug(server, scheduler):
    pin(scheduler, "req-1", [KEY_A])
    pin(scheduler, "req-2", [KEY_B])  # another request's commit is not this one's
    with pytest.raises(AssertionError, match="was not committed by req-1"):
        scheduler.prepare_load("req-1", [KEY_B], [None])


def test_a_load_after_a_detach_has_no_chunk_ids_and_tells_the_server_nothing(server, scheduler):
    pin(scheduler, "req-1", [KEY_A])
    server.handler = lambda m: UnknownClient(call_id=m.call_id)  # the server restarted
    assert scheduler.prepare_store("req-1", [KEY_B], [None], [0], "on_compute") is None
    assert not scheduler.attached

    assert scheduler.prepare_load("req-1", [KEY_A], [None]) is None
    assert server.sent(PrepareLoad) == []


def test_the_end_of_the_step_releases_what_its_load_did_not_take(server, scheduler):
    pin(scheduler, "req-1", [KEY_A, KEY_B])
    [commit] = server.sent(CommitHits)
    scheduler.prepare_load("req-1", [KEY_B], [None])
    scheduler.end_step(["req-1"])
    [release] = server.of_type(Release)
    assert release.call_id == commit.call_id


def test_a_load_that_takes_every_key_releases_nothing(server, scheduler):
    pin(scheduler, "req-1", [KEY_A])
    scheduler.prepare_load("req-1", [KEY_A], [None])
    scheduler.end_step(["req-1"])
    scheduler.complete_transfers([("req-1", CompletedTransfer(keys=[KEY_A], store=False, success=True))])
    server.of_type(CompleteTransfers)  # sent after any Release, on the same socket
    assert server.sent(Release) == []


def test_a_loads_completion_names_the_commit_it_loaded_from(server, scheduler):
    """The server holds a load's pins under its commit's call id, so the completion
    names it, and releases exactly that load's pins."""
    pin(scheduler, "req-1", [KEY_A])
    [commit] = server.sent(CommitHits)
    scheduler.prepare_load("req-1", [KEY_A], [None])
    scheduler.end_step(["req-1"])
    scheduler.complete_transfers([("req-1", CompletedTransfer(keys=[KEY_A], store=False, success=True))])
    [notice] = server.of_type(CompleteTransfers)
    assert [transfer.call_id for transfer in notice.transfers] == [commit.call_id]


def test_a_stores_completion_names_the_store_that_reserved_its_chunks(server, scheduler):
    plan = scheduler.prepare_store("req-1", [KEY_A], [0], [0], "on_compute")
    assert plan is not None and plan.keys_to_store
    [reserved] = server.of_type(PrepareStore)
    scheduler.complete_transfers([("req-1", CompletedTransfer(keys=plan.keys_to_store, store=True, success=True))])
    [notice] = server.of_type(CompleteTransfers)
    assert [transfer.call_id for transfer in notice.transfers] == [reserved.call_id]


def test_a_stores_completion_names_its_own_requests_store_of_the_key(server, scheduler):
    """Two requests' plans can hold the same key, as when an old request's copy
    completes after a re-attach. Each completion finishes its own request's store,
    not the oldest plan holding the key."""
    scheduler.prepare_store("req-1", [KEY_A], [0], [0], "on_compute")
    scheduler.prepare_store("req-2", [KEY_A], [0], [0], "on_compute")
    first, second = server.of_type(PrepareStore)
    scheduler.complete_transfers([("req-2", CompletedTransfer(keys=[KEY_A], store=True, success=True))])
    scheduler.complete_transfers([("req-3", CompletedTransfer(keys=[KEY_A], store=True, success=True))])
    scheduler.complete_transfers([("req-1", CompletedTransfer(keys=[KEY_A], store=True, success=True))])
    notices = server.of_type(CompleteTransfers)
    assert [n.transfers[0].call_id for n in notices] == [second.call_id, None, first.call_id]


def test_a_deferred_load_of_a_reclaimed_commit_fails(server, scheduler):
    """A Reclaim that arrives between the commit and a deferred load releases the
    commit, so the load fails instead of reading chunks the server may reuse."""
    pin(scheduler, "req-1", [KEY_A])
    [commit] = server.sent(CommitHits)
    server.start(Reclaim(call_id=commit.call_id))
    roundtrip(scheduler)  # the Reclaim is waiting in the session, not answered yet
    assert server.sent(Release) == []
    assert scheduler.prepare_load("req-1", [KEY_A], [None]) is None
    roundtrip(scheduler)  # the Release notice has reached the server
    assert [r.call_id for r in server.sent(Release)] == [commit.call_id]
    assert server.sent(PrepareLoad) == []


def test_a_pinned_commit_not_loaded_yet_outlives_its_step_while_its_request_is_live(server, scheduler):
    # vLLM may load in a later step, as with a deferred async load, and names the
    # request whose plan stays live.
    pin(scheduler, "req-1", [KEY_A])
    scheduler.end_step(["req-1"])
    settle(scheduler, "req-1", KEY_A)
    assert scheduler.lookup("req-1", KEY_A) == "hit"
    assert scheduler.prepare_load("req-1", [KEY_A], [None]) == [0]
    assert server.sent(Release) == []
    assert len(server.sent(CommitHits)) == 1


def test_the_end_of_the_step_releases_a_commit_of_a_request_that_is_not_live(server, scheduler):
    pin(scheduler, "req-1", [KEY_A])
    [commit] = server.sent(CommitHits)
    # vLLM will not load it, so the pins it holds are released: no engine on the
    # node can evict those chunks until then. The key is readable again, and the
    # request would have to commit to it anew to load it.
    scheduler.end_step([])
    [release] = server.of_type(Release)
    assert release.call_id == commit.call_id
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"


def test_a_commit_whose_reply_has_not_arrived_outlives_a_step_its_request_was_not_live_in(server, scheduler):
    """vLLM skips a request while its committed keys answer "hit_pending", so the
    request is not live in the step that sent its commit. The commit is kept until
    its reply arrives, so the next step finds the keys pinned."""
    assert settle(scheduler, "req-1", KEY_A) == "hit_pending"
    assert scheduler.commit_hits("req-1", [KEY_A])  # step N: vLLM skips the request
    scheduler.end_step([])  # the reply has not arrived yet
    roundtrip(scheduler)
    assert scheduler.lookup("req-1", KEY_A) == "hit"  # step N+1: the reply has arrived
    assert scheduler.commit_hits("req-1", [KEY_A])
    assert server.sent(Release) == []
    assert len(server.sent(CommitHits)) == 1


# --- Stores -----------------------------------------------------------------------


def test_prepare_store_returns_the_keys_to_store_their_chunks_and_the_keys_to_retry(server, scheduler):
    server.handler = lambda m: StoreSpec(call_id=m.call_id, keys_to_store=[KEY_A], chunk_ids=[3], keys_to_retry=[KEY_B])
    spec = scheduler.prepare_store("req-1", [KEY_A, KEY_B], [16, 32], [0, 0], "on_compute")
    assert spec is not None
    assert (spec.keys_to_store, spec.chunk_ids, spec.keys_to_retry) == ([KEY_A], [3], [KEY_B])


def test_a_store_without_space_is_skipped(server, scheduler):
    server.handler = lambda m: NoSpace(call_id=m.call_id)
    assert scheduler.prepare_store("req-1", [KEY_A], [16], [0], "on_compute") is None
    assert scheduler.attached


def test_a_store_that_times_out_releases_its_call_before_detaching(server, make_client):
    # The server may have reserved chunks for the store all the same, and it holds
    # them under the call's id: the release frees them.
    client = make_client(call_timeout_ms=20)
    assert client.attach(rank=None) == REGION
    server.handler = lambda m: None if isinstance(m, PrepareStore) else serve_everything(m)

    assert client.prepare_store("req-1", [KEY_A], [16], [0], "on_compute") is None
    assert not client.attached
    [store] = server.of_type(PrepareStore)
    [release] = server.of_type(Release)
    assert release.call_id == store.call_id


def test_a_detached_client_skips_every_store(server, make_client):
    client = make_client()
    assert client.prepare_store("req-1", [KEY_A], [16], [0], "on_compute") is None
    client.attach(rank=0)  # a round trip on the same socket, after the store would have gone out
    assert server.sent(PrepareStore) == []


def chunk(n: int, group: int = 0) -> OffloadKey:
    """A key of KV cache group ``group``: a block hash, then the group index."""
    return bytes([n]) * 32 + group.to_bytes(4, "big")


def roundtrip(client: KVPooldClient) -> None:
    """Return once the server has answered everything the client sent before."""
    assert client._session.call(Lookup, timeout_ms=2000, req_id="barrier", key=KEY_A)[1] is not None


def store_spec(stored: int, retried: int = 0):
    """A server that stores the first ``stored`` offered keys and retries the next ``retried``."""

    def answer(m: Request) -> FromServer:
        if isinstance(m, PrepareStore):
            return StoreSpec(
                call_id=m.call_id,
                keys_to_store=m.keys[:stored],
                chunk_ids=list(range(stored)),
                keys_to_retry=m.keys[stored : stored + retried],
            )
        return serve_everything(m)

    return answer


def test_a_deferrable_store_is_answered_retry_and_then_from_the_reply(server, scheduler):
    keys = [chunk(1), chunk(2)]
    first = scheduler.prepare_store("req-1", keys, [16, 32], [0] * len(keys), "on_compute", deferrable=True)
    assert first is not None
    assert (first.keys_to_store, first.chunk_ids, first.keys_to_retry) == ([], [], keys)
    roundtrip(scheduler)

    second = scheduler.prepare_store("req-1", keys, [16, 32], [0] * len(keys), "on_compute", deferrable=True)
    assert second is not None
    assert (second.keys_to_store, second.chunk_ids, second.keys_to_retry) == (keys, [0, 1], [])
    assert len(server.sent(PrepareStore)) == 1


def test_an_offer_before_the_reply_arrives_is_answered_retry_again_and_sends_nothing(server, scheduler):
    server.handler = lambda m: None if isinstance(m, PrepareStore) else serve_everything(m)
    keys = [chunk(1)]
    scheduler.prepare_store("req-1", keys, [16], [0] * len(keys), "on_compute", deferrable=True)
    again = scheduler.prepare_store("req-1", keys, [16], [0] * len(keys), "on_compute", deferrable=True)
    assert again is not None
    assert (again.keys_to_store, again.keys_to_retry) == ([], keys)
    roundtrip(scheduler)
    assert len(server.sent(PrepareStore)) == 1
    assert server.sent(Release) == []


def test_later_chunks_of_the_offer_are_retried_after_the_reply_names_keys_to_retry(server, scheduler):
    server.handler = store_spec(stored=1, retried=1)
    scheduler.prepare_store("req-1", [chunk(1), chunk(2)], [16, 32], [0, 0], "on_compute", deferrable=True)
    roundtrip(scheduler)

    plan = scheduler.prepare_store(
        "req-1", [chunk(1), chunk(2), chunk(3)], [16, 32, 48], [0, 0, 0], "on_compute", deferrable=True
    )

    assert plan is not None
    assert (plan.keys_to_store, plan.keys_to_retry) == ([chunk(1)], [chunk(2), chunk(3)])


def test_another_groups_chunks_extend_the_offer(server, scheduler):
    scheduler.prepare_store("req-1", [chunk(1, group=0)], [64], [0], "on_compute", deferrable=True)
    roundtrip(scheduler)

    # Group 1's chunk ends before group 0's, and group 1 had no keys in the offer.
    plan = scheduler.prepare_store(
        "req-1", [chunk(1, group=0), chunk(2, group=1)], [64, 16], [0, 1], "on_compute", deferrable=True
    )

    assert plan is not None
    assert (plan.keys_to_store, plan.keys_to_retry) == ([chunk(1, group=0)], [chunk(2, group=1)])


@pytest.mark.parametrize(
    ("keys", "positions"),
    [
        ([chunk(2)], [32]),  # an earlier key dropped
        ([chunk(0), chunk(1), chunk(2)], [8, 16, 32]),  # a key added before the others of its group
        ([chunk(1), chunk(2), chunk(3)], [16, 32, None]),  # a key added with no position
    ],
    ids=["dropped", "before", "no-position"],
)
def test_another_offer_gives_the_reservation_back_and_is_sent_again(server, scheduler, keys, positions):
    scheduler.prepare_store("req-1", [chunk(1), chunk(2)], [16, 32], [0, 0], "on_compute", deferrable=True)
    roundtrip(scheduler)
    [first] = server.sent(PrepareStore)

    plan = scheduler.prepare_store("req-1", keys, positions, [0] * len(keys), "on_compute", deferrable=True)

    assert plan is not None
    assert (plan.keys_to_store, plan.keys_to_retry) == ([], keys)
    roundtrip(scheduler)
    [abandon] = server.sent(Release)
    assert abandon.call_id == first.call_id
    # The reservation is given back before the new offer reserves anything.
    order = [type(m) for m in server.received if isinstance(m, PrepareStore | Release)]
    assert order == [PrepareStore, Release, PrepareStore]


def test_the_same_keys_with_no_positions_take_the_reply(server, scheduler):
    scheduler.prepare_store("req-1", [chunk(1)], [None], [0], "on_compute", deferrable=True)
    roundtrip(scheduler)
    plan = scheduler.prepare_store("req-1", [chunk(1)], [None], [0], "on_compute", deferrable=True)
    assert plan is not None
    assert plan.keys_to_store == [chunk(1)]
    assert server.sent(Release) == []


def test_a_deferrable_store_without_space_is_skipped_on_the_next_offer(server, scheduler):
    server.handler = lambda m: NoSpace(call_id=m.call_id) if isinstance(m, PrepareStore) else serve_everything(m)
    scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    roundtrip(scheduler)
    assert scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True) is None
    # Nothing was reserved, so nothing is given back.
    roundtrip(scheduler)
    assert server.sent(Release) == []


def test_a_finished_or_preempted_request_gives_its_reservation_back(server, scheduler):
    scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    scheduler.prepare_store("req-2", [chunk(2)], [16], [0], "on_compute", deferrable=True)
    roundtrip(scheduler)
    calls = {m.req_id: m.call_id for m in server.sent(PrepareStore)}

    scheduler.release_preempted(["req-2"])
    scheduler.request_finished("req-1")

    server.of_type(RequestFinished)
    assert [m.call_id for m in server.sent(Release)] == [calls["req-2"], calls["req-1"]]
    order = [type(m) for m in server.received if isinstance(m, Release | RequestFinished)]
    assert order == [Release, Release, RequestFinished]


def test_a_reply_to_a_store_given_back_is_dropped(server, scheduler):
    replies: list[Request] = []
    server.handler = lambda m: replies.append(m) if isinstance(m, PrepareStore) else serve_everything(m)
    scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    scheduler.request_finished("req-1")
    # The reply arrives after the client gave the store back.
    server.handler = serve_everything
    scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    roundtrip(scheduler)
    plan = scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    assert plan is not None and plan.keys_to_store == [chunk(1)]


def test_a_deferrable_drain_is_sent_without_waiting_and_names_itself_a_drain(server, scheduler):
    plan = scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True, drain=True)
    assert plan is not None
    assert (plan.keys_to_store, plan.keys_to_retry) == ([], [chunk(1)])
    [sent] = server.of_type(PrepareStore)
    assert sent.drain


def test_a_store_that_waits_keeps_the_requests_store(server, scheduler):
    scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    scheduler.prepare_store("req-1", [chunk(9)], [None], [0], "on_compute")  # a hand-off of a state block
    roundtrip(scheduler)
    assert server.sent(Release) == []
    plan = scheduler.prepare_store("req-1", [chunk(1)], [16], [0], "on_compute", deferrable=True)
    assert plan is not None and plan.keys_to_store == [chunk(1)]


def test_a_steps_transfers_go_in_one_notice_in_order(server, scheduler):
    transfers = [
        CompletedTransfer(keys=[KEY_A], store=True, success=False),
        CompletedTransfer(keys=[KEY_B], store=False, success=True),
    ]
    scheduler.complete_transfers([("req-1", transfer) for transfer in transfers])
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


def test_a_submission_whose_deadline_passed_is_reported_to_take_replies(server, make_client):
    """``take_replies`` is the only place a submission is given up on: a ``call`` that
    times out past a submission's deadline leaves it for ``take_replies`` to settle
    as None."""
    client = make_client(submit_timeout_ms=20)
    assert client.attach(rank=None) == REGION
    server.handler = lambda m: None
    assert client.lookup("req-1", KEY_A) == "retry"
    lookup = server.of_type(Lookup)[0]
    # A call that times out after the lookup's deadline: nothing gives the lookup up
    # in passing, so take_replies still reports it.
    assert client._session.call(Lookup, timeout_ms=100, req_id="barrier", key=KEY_B)[1] is None
    assert client._session.take_replies() == {lookup.call_id: None}


def test_a_submission_is_given_up_on_within_its_own_timeout(server, make_client):
    """Submissions are given up on in submit order, each once its own deadline passes:
    a shorter timeout submitted first is settled while a later, longer one waits."""
    client = make_client()
    assert client.attach(rank=None) == REGION
    server.handler = lambda m: None
    short = client._session.submit(Lookup, timeout_ms=20, req_id="short", key=KEY_A)
    long = client._session.submit(Lookup, timeout_ms=5000, req_id="long", key=KEY_B)
    time.sleep(0.1)  # past the short deadline only
    assert client._session.take_replies() == {short: None}
    assert long not in client._session.take_replies()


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
    client.end_step(["req-1"])
    server.of_type(Lookup)  # the request has gone out
    # The answer is read by a later lookup, of the key or of another.
    assert settle(client, "req-1", KEY_A) == "miss"
    assert not client.attached


def test_a_client_whose_server_is_gone_misses_and_skips_stores_without_waiting(scheduler, monkeypatch):
    monkeypatch.setattr(Session, "connected", lambda self, timeout_ms=0: False)  # no server connected
    start = time.monotonic()
    assert scheduler.lookup("req-1", KEY_A) == "miss"
    assert not scheduler.attached
    assert scheduler.prepare_store("req-1", [KEY_A], [16], [0], "on_compute") is None
    assert time.monotonic() - start < 0.2  # the call timeout


def test_a_detached_client_reattaches_at_the_next_step_boundary(server, scheduler):
    """UnknownClient detaches the client, which serves without the pool until
    the step boundary at which it attaches again."""
    server.handler = lambda m: UnknownClient(call_id=m.call_id)
    scheduler.lookup("req-1", KEY_A)
    scheduler.end_step(["req-1"])
    assert settle(scheduler, "req-1", KEY_A) == "miss"
    server.handler = serve_everything
    assert not scheduler.attached
    assert scheduler.lookup("req-2", KEY_A) == "miss"
    assert scheduler.prepare_store("req-2", [KEY_A], [16], [0], "on_compute") is None
    assert len(server.of_type(Attach)) == 1

    wait_until_attached(scheduler)
    assert len(server.of_type(Attach)) == 2
    assert scheduler.lookup("req-2", KEY_A) == "retry"


def test_a_detached_client_drops_its_commits_without_releasing_them(server, scheduler):
    # Leave, at close, releases what the server still holds for the engine.
    pin(scheduler, "req-1", [KEY_A])
    server.handler = lambda m: UnknownClient(call_id=m.call_id)
    scheduler.lookup("req-2", KEY_B)
    scheduler.end_step(["req-1", "req-2"])
    assert settle(scheduler, "req-2", KEY_B) == "miss"
    assert not scheduler.attached
    scheduler.request_finished("req-1")
    server.of_type(RequestFinished)
    assert server.sent(Release) == []


# --- Close ------------------------------------------------------------------------


def wait_until_attached(client: KVPooldClient, timeout_s: float = 5.0) -> None:
    """Run step boundaries until the client has attached again, or fail."""
    deadline = time.monotonic() + timeout_s
    while not client.attached and time.monotonic() < deadline:
        client.end_step([])
        time.sleep(0.01)
    assert client.attached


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
def test_a_detach_sends_no_leave_and_close_sends_it_on_the_reattached_session(
    server, make_client, answer, submit_timeout_ms
):
    """A detach sends no Leave, since the workers may still be copying into the
    engine's chunks; the server holds the old session's records until the
    transfer timeout. Close sends Leave on the re-attached session only."""
    client = make_client(submit_timeout_ms=submit_timeout_ms)
    assert client.attach(rank=None) == REGION
    server.handler = answer
    client.lookup("req-1", KEY_A)
    client.end_step(["req-1"])
    server.of_type(Lookup)  # the request has gone out
    settle(client, "req-1", KEY_A)
    assert not client.attached

    assert server.of_type(Leave) == []

    server.handler = serve_everything
    wait_until_attached(client)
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


# --- Reclaim ----------------------------------------------------------------------


def index_matches(client: KVPooldClient) -> bool:
    """Whether the call-id index names exactly the client's current commits and stores."""
    expected = {commit.submission.call_id: req_id for req_id, commit in client._commits.items()}
    expected |= {store.submission.call_id: req_id for req_id, store in client._stores.items()}
    return client._requests_by_call == expected


def test_the_call_index_follows_every_commit_and_store(server, scheduler):
    pin(scheduler, "r1", [KEY_A])
    assert scheduler.commit_hits("r1", [KEY_B])  # a commit to other keys replaces it
    assert scheduler.prepare_store("r2", [KEY_A], [0], [0], "on_compute", deferrable=True) is not None
    assert index_matches(scheduler)
    roundtrip(scheduler)
    scheduler.prepare_store("r2", [KEY_A], [0], [0], "on_compute", deferrable=True)  # takes the reply
    scheduler.request_finished("r1")
    assert index_matches(scheduler)
    assert scheduler._requests_by_call == {}


def test_a_draining_reply_detaches_the_client(server, scheduler):
    """The server is going away, so the engine serves without the pool instead of
    waiting out a call timeout on each call."""
    server.handler = lambda m: Draining(call_id=m.call_id) if isinstance(m, CommitHits) else serve_everything(m)
    assert scheduler.commit_hits("r1", [KEY_A])
    roundtrip(scheduler)  # the draining reply arrives while this one waits
    assert not scheduler.commit_hits("r2", [KEY_A])
    assert not scheduler.attached


def test_a_late_draining_reply_to_a_timed_out_call_is_taken(server, scheduler):
    """A blocking call that timed out has no deadline, but the Draining that answers
    it late is still handed out, so the client can detach."""
    server.handler = lambda m: None if isinstance(m, CommitHits) else serve_everything(m)
    call_id, reply = scheduler._session.call(CommitHits, timeout_ms=20, req_id="r1", keys=[KEY_A])
    assert reply is None
    server.handler = serve_everything
    server.start(Draining(call_id=call_id))
    roundtrip(scheduler)  # the Draining arrives while this one waits
    assert scheduler._session.take_replies() == {call_id: Draining(call_id=call_id)}


def test_a_probe_is_discarded(server, scheduler):
    """A probe only tells the server the connection is there; the client ignores it."""
    server.start(Probe())
    for _ in range(50):
        assert scheduler.lookup("r1", KEY_A) in ("retry", "hit_pending", "miss")
    assert scheduler.attached


def test_a_reclaim_of_a_commit_the_engine_never_loaded_is_released(server, scheduler):
    """The server asks for a commit the engine has not handed to a copy, so the
    client releases it and the server frees the pins."""
    assert scheduler.commit_hits("r1", [KEY_A])
    scheduler.lookup("r1", KEY_A)  # take the commit's reply
    [committed] = server.of_type(CommitHits)

    server.start(Reclaim(call_id=committed.call_id))
    # The client reads the Reclaim on a call of its own, so keep making them until
    # it has answered: the Reclaim crosses the socket in between.
    for _ in range(200):
        scheduler.lookup("r2", KEY_B)
        released = server.sent(Release)
        if released:
            break
    assert [r.call_id for r in released] == [committed.call_id]

    # The commit is stale, not reusable: vLLM computes the tokens instead of
    # loading chunk ids the server has already freed.
    assert not scheduler.commit_hits("r1", [KEY_A]), "a released commit is not reused"
    assert server.sent(Release) == [released[0]], "and it is not released a second time"


def test_a_reclaim_of_a_call_the_client_does_not_know_is_released(server, scheduler):
    """A call the client gave up on, or never made: the server holds something the
    client can no longer name, so the client releases it."""
    scheduler.lookup("r1", KEY_A)  # the client has sent something, so the server can reach it
    server.start(Reclaim(call_id=999_999))
    for _ in range(200):
        scheduler.lookup("r2", KEY_B)
        released = server.sent(Release)
        if released:
            break
    assert [r.call_id for r in released] == [999_999]
    assert scheduler.attached


def test_a_reclaim_of_a_commit_the_engine_is_loading_is_left_alone(server, scheduler):
    """A commit the engine already handed to a copy keeps its pins: the copy reads
    the chunk, and its completion frees them."""
    assert scheduler.commit_hits("r1", [KEY_A])
    # Keep asking until the commit's reply has arrived and pinned the key.
    for _ in range(200):
        if scheduler.lookup("r1", KEY_A) == "hit":
            break
    [committed] = server.of_type(CommitHits)
    scheduler.prepare_load("r1", [KEY_A], [0])

    server.start(Reclaim(call_id=committed.call_id))
    # Keep the client busy so it reads the Reclaim, and check it answers nothing.
    for _ in range(200):
        scheduler.lookup("r2", KEY_B)
    assert server.sent(Release) == []


def test_a_reclaim_of_a_pending_store_drops_it_so_the_next_offer_is_sent(server, scheduler):
    """A deferrable store's reply has not been used when the server reclaims it, so
    the client must not hand the engine its chunk ids: the next offer goes to the
    server again, which no longer holds those chunks."""
    assert scheduler.prepare_store("r1", [KEY_A], [0], [0], "on_compute", deferrable=True) is not None
    [sent] = server.of_type(PrepareStore)

    server.start(Reclaim(call_id=sent.call_id))
    for _ in range(200):
        scheduler.lookup("r2", KEY_B)  # a call, so the Reclaim is read
        if server.sent(Release):
            break

    assert [r.call_id for r in server.sent(Release)] == [sent.call_id]
    before = len(server.sent(PrepareStore))
    # The next offer is a fresh one: the dropped reply's chunk ids are not handed
    # out, and the server reserves again.
    assert scheduler.prepare_store("r1", [KEY_A], [0], [0], "on_compute", deferrable=True) is not None
    assert len(server.of_type(PrepareStore, count=before + 1)) == before + 1, "the offer is sent again"


def test_a_reclaim_of_a_store_already_handed_to_the_engine_is_not_released(server, scheduler):
    """A worker may still be writing the chunks of a store whose plan went to the
    engine, so the client leaves the reservation alone: its completion, or the
    server's transfer timeout, frees it. Releasing here would let the server hand a
    chunk to another store while the worker writes into it."""
    plan = scheduler.prepare_store("r1", [KEY_A], [0], [0], "on_compute")
    assert plan is not None and plan.keys_to_store
    [sent] = server.of_type(PrepareStore)

    server.start(Reclaim(call_id=sent.call_id))
    for _ in range(200):
        scheduler.lookup("r2", KEY_B)
    assert server.sent(Release) == [], "the store is in use"

    # Its completion ends the reservation, and then a reclaim is released.
    scheduler.complete_transfers([("r1", CompletedTransfer(keys=plan.keys_to_store, store=True, success=True))])
    server.of_type(CompleteTransfers)
    server.start(Reclaim(call_id=sent.call_id))
    for _ in range(200):
        scheduler.lookup("r3", KEY_A)
        if server.sent(Release):
            break
    assert [r.call_id for r in server.sent(Release)] == [sent.call_id]


def test_a_probe_during_a_store_that_waits_for_its_reply_is_discarded(server, scheduler):
    """The server probes on its own schedule, so a probe can come ahead of the
    reply a blocking call waits for. It has no call id; the call takes the reply."""

    def probe_then_answer(message: Request) -> FromServer:
        if isinstance(message, PrepareStore):
            server.start(Probe())
        return serve_everything(message)

    server.handler = probe_then_answer
    plan = scheduler.prepare_store("req-1", [KEY_A], [0], [0], "on_handoff", deferrable=False)
    assert plan is not None and plan.keys_to_store == [KEY_A]
    assert scheduler.attached


# --- A lost connection ------------------------------------------------------------


def test_a_client_waiting_for_a_reply_detaches_once_the_server_is_gone(server, make_client):
    """Fail fast: vLLM retries a request waiting on a reply every step, and the
    first call after the connection drops detaches the client. It does not wait
    out the submit timeout."""
    client = make_client(submit_timeout_ms=60_000)
    assert client.attach(rank=None) == REGION
    server.handler = lambda message: None  # the lookup's reply never comes
    assert client.lookup("req-1", KEY_A) == "retry"
    server.close()
    deadline = time.monotonic() + 2
    while client.attached and time.monotonic() < deadline:
        client.lookup("req-1", KEY_A)
        time.sleep(0.01)
    assert not client.attached
    assert client.lookup("req-1", KEY_A) == "miss"


def test_a_store_that_waits_for_its_reply_returns_once_the_server_is_gone(server, make_client):
    """A blocking call stops waiting as soon as the connection drops, rather than
    at its timeout."""
    client = make_client(call_timeout_ms=30_000)
    assert client.attach(rank=None) == REGION

    def close_instead_of_answering(message: Request) -> FromServer | None:
        if isinstance(message, PrepareStore):
            threading.Thread(target=server.close).start()
            return None
        return serve_everything(message)

    server.handler = close_instead_of_answering
    start = time.monotonic()
    assert client.prepare_store("req-1", [KEY_A], [0], [0], "on_handoff", deferrable=False) is None
    assert time.monotonic() - start < 5
    assert not client.attached


# --- Re-attach after a restart ---------------------------------------------------


OTHER_REGION = ShmFileRegion(
    region_id=b"other", num_chunks=4, kv_bytes_per_chunk=KV_BYTES_PER_CHUNK, segments=[("/x", 0, 4 << 20)]
)


def test_a_client_whose_server_restarts_reattaches_on_a_fresh_session(restartable_server):
    """A clean restart keeps the region: the client attaches again at a step
    boundary and the keys stored before the restart are hits."""
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    old_session, old_session_id = client._session, client.session_id
    assert settle_store(client, server, "req-1", KEY_A) == [0]
    server.close()

    # The next call notices the drop; the next step boundary opens a session to
    # the address, which a restarted server binds again.
    assert client.lookup("req-1", KEY_A) == "miss"
    assert not client.attached
    assert client._session is not old_session
    assert old_session._context.closed
    assert client.session_id != old_session_id

    again = restartable_server()
    wait_until_attached(client)
    assert client.attached
    assert client._session is not old_session
    assert client.session_id != old_session_id
    assert [a.session_id for a in again.of_type(Attach)] == [client.session_id]
    assert client.lookup("req-2", KEY_A) == "retry"
    assert settle(client, "req-2", KEY_A) == "hit_pending"
    pin(client, "req-2", [KEY_A])
    assert client.lookup("req-2", KEY_A) == "hit"
    assert client.prepare_load("req-2", [KEY_A], [None]) == [0]
    client.close()
    assert len(again.of_type(Leave)) == 1


def test_a_client_waits_without_blocking_while_the_server_is_down(restartable_server, monkeypatch):
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"  # notices the drop

    polls: list[int] = []
    real_connected = Session.connected

    def counted(self, timeout_ms: int = 0) -> bool:
        polls.append(timeout_ms)
        return real_connected(self, timeout_ms)

    monkeypatch.setattr(Session, "connected", counted)
    monkeypatch.setattr(client, "_reattach_not_before", 0.0)  # past the backoff
    start = time.monotonic()
    for _ in range(100):
        client.end_step([])
    assert time.monotonic() - start < 0.5, "a step does not wait for the server"
    assert polls and set(polls) == {0}, "a step only polls the connection"
    assert not client.attached

    again = restartable_server()
    wait_until_attached(client)
    assert client.attached
    assert [a.session_id for a in again.of_type(Attach)] == [client.session_id]


def test_a_new_region_leaves_the_client_detached_for_good(restartable_server):
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"  # notices the drop

    again = restartable_server()
    again.handler = lambda m: (
        AttachOk(call_id=m.call_id, region=OTHER_REGION) if isinstance(m, Attach) else serve_everything(m)
    )
    for _ in range(500):
        client.end_step([])
        if again.of_type(Attach) and not client._waiting:
            break
        time.sleep(0.01)
    assert not client.attached
    assert not client._waiting, "the client gave up"
    [attach] = again.of_type(Attach)
    assert attach.session_id == client.session_id

    # Nothing reaches that server, and close sends Leave for the attach it took.
    assert client.lookup("req-1", KEY_A) == "miss"
    assert client.commit_hits("req-1", [KEY_A]) is False
    time.sleep(0.1)
    assert again.sent(Lookup) == []
    assert again.sent(CommitHits) == []
    client.close()
    assert len(again.of_type(Leave)) == 1


def test_a_draining_server_answers_attach_with_draining_and_the_client_tries_again(restartable_server):
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    old_session_id = client.session_id
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"  # notices the drop

    draining = restartable_server()
    draining.handler = lambda m: Draining(call_id=m.call_id)
    for _ in range(500):
        client.end_step([])
        if draining.sent(Attach):
            break
        time.sleep(0.01)
    [first] = draining.of_type(Attach)
    assert first.session_id != old_session_id
    assert not client.attached

    # The draining answer starts a new session; once the server answers, the
    # next step boundary attaches on it.
    draining.handler = serve_everything
    for _ in range(500):
        client.end_step([])
        if client.attached:
            break
        time.sleep(0.01)
    assert client.attached
    assert client.session_id != first.session_id
    client.close()


def test_unknown_client_makes_the_client_reattach(restartable_server):
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    old_session = client._session
    server.handler = lambda m: UnknownClient(call_id=m.call_id)
    assert settle(client, "req-1", KEY_A) == "miss"
    assert not client.attached
    assert client._session is not old_session

    server.handler = serve_everything
    wait_until_attached(client)
    assert client.attached
    assert client._session is not old_session
    client.close()


def test_completions_reported_after_a_reattach_are_sent_without_a_call_id(restartable_server):
    """vLLM may report a copy that started before the restart after the client
    re-attached. The client holds no call for it, so the completion names none and
    the server completes nothing."""
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"

    again = restartable_server()
    wait_until_attached(client)
    client.complete_transfers(
        [
            ("req-1", CompletedTransfer(keys=[KEY_A], store=False, success=True)),
            ("req-1", CompletedTransfer(keys=[KEY_B], store=True, success=True)),
        ]
    )
    [notice] = again.of_type(CompleteTransfers)
    assert [transfer.call_id for transfer in notice.transfers] == [None, None]
    client.close()


def test_close_after_a_reattach_sends_one_leave_on_the_current_session(restartable_server):
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    old_session = client._session
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"
    again = restartable_server()
    wait_until_attached(client)
    assert client.attached
    client.close()

    assert len(again.of_type(Leave)) == 1
    assert len(again.sent(Leave)) == 1, "nothing is sent on the closed session"
    assert old_session._context.closed
    client.close()  # idempotent


def server_address(server: FakeServer) -> str:
    """The address a scripted server is bound to."""
    return server.address


def settle_store(client: KVPooldClient, server: FakeServer, req_id: str, key: OffloadKey) -> list[int]:
    """Store one key, waiting for the reply, and return its chunk ids."""
    plan = client.prepare_store(req_id, [key], [0], [0], "on_compute")
    assert plan is not None
    assert plan.keys_to_store == [key]
    client.complete_transfers([(req_id, CompletedTransfer(keys=[key], store=True, success=True))])
    server.of_type(CompleteTransfers)
    return plan.chunk_ids


# --- Re-attach edge cases ---------------------------------------------------------


def test_a_load_deferred_across_a_reattach_does_not_crash(restartable_server):
    """A commit is pinned and vLLM defers its load. The server goes away, the
    client detaches and re-attaches, and the deferred load finds no commit: it
    must fail without an assertion so vLLM recomputes the tokens."""
    server = restartable_server()
    client = KVPooldClient(
        server_address(server), "engine-a", KV_BYTES_PER_CHUNK, call_timeout_ms=200, submit_timeout_ms=2000
    )
    assert client.attach(rank=None) == REGION
    pin(client, "req-1", [KEY_A])
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"
    assert not client.attached

    again = restartable_server()
    wait_until_attached(client)
    assert client.attached
    # The re-attach dropped the commit; the deferred load must not assert.
    assert client.prepare_load("req-1", [KEY_A], [None]) is None
    assert again.sent(PrepareLoad) == []


def test_a_timed_out_stores_release_reaches_a_live_server_and_the_detach_sends_no_leave(server, make_client):
    """A store that waits for its reply times out, queues Release, and detaches.
    The session the detach closes flushes the Release, and sends no Leave: the
    workers may still be copying into chunks the engine holds."""
    client = make_client(call_timeout_ms=20)
    assert client.attach(rank=None) == REGION
    server.handler = lambda m: None if isinstance(m, PrepareStore) else serve_everything(m)
    assert client.prepare_store("req-1", [KEY_A], [16], [0], "on_handoff", deferrable=False) is None
    assert not client.attached
    [store_sent] = server.of_type(PrepareStore)
    [release] = server.of_type(Release)
    assert release.call_id == store_sent.call_id
    assert server.of_type(Leave) == []


def test_a_reattach_does_not_block_end_step_when_the_server_never_answers(restartable_server):
    """A server that accepts the connection and never answers the attach costs
    end_step no wait: the Attach is submitted, and its reply is read later."""
    server = restartable_server()
    client = KVPooldClient(
        server_address(server),
        "engine-a",
        KV_BYTES_PER_CHUNK,
        attach_timeout_ms=200,
        call_timeout_ms=200,
        submit_timeout_ms=2000,
    )
    assert client.attach(rank=None) == REGION
    server.close()
    assert client.lookup("req-1", KEY_A) == "miss"  # notices the drop

    silent = restartable_server()
    silent.handler = lambda m: None
    start = time.monotonic()
    for _ in range(100):
        client.end_step([])
    assert time.monotonic() - start < 0.5, "a step does not wait for the server"
    assert not client.attached
    # ZMQ reconnects on its own interval; once the connection is up, the first
    # step boundary submits the attach without waiting, and the next reads it.
    deadline = time.monotonic() + 5
    while not silent.sent(Attach) and time.monotonic() < deadline:
        client.end_step([])
        time.sleep(0.01)
    assert len(silent.sent(Attach)) == 1
    assert client._reattach_call_id is not None

    # Once it answers, a later step boundary reads the reply.
    silent.handler = serve_everything
    wait_until_attached(client)
    assert client.attached
    client.close()


@pytest.fixture
def capture_kvpoold_logs(caplog):
    """caplog with its handler on the kvpoold logger only.

    The adapter's logging setup sets ``propagate = False`` on that logger, so
    its records do not reach caplog's root handler when the whole suite runs.
    Attaching the handler to the logger catches them. pytest puts the same
    handler on the root logger for each test phase, and the adapter's handler
    passes each record on to the ``vllm`` logger, which may reach the root too.
    So while the fixture holds the logger, caplog's handler is its only one and
    it does not propagate, and each record is captured once.
    """
    logger = logging.getLogger("kvpoold")
    handlers, propagate = logger.handlers[:], logger.propagate
    logger.handlers = [caplog.handler]
    logger.propagate = False
    caplog.set_level("DEBUG", logger="kvpoold")
    yield caplog
    logger.handlers = handlers
    logger.propagate = propagate


@pytest.mark.parametrize(
    "answer",
    [
        lambda m: Refused(call_id=m.call_id, reason="not now") if isinstance(m, Attach) else None,
        lambda m: Draining(call_id=m.call_id),
        lambda m: None,
        # Accepts every attach and forgets the client at its next request.
        lambda m: (
            AttachOk(call_id=m.call_id, region=REGION) if isinstance(m, Attach) else UnknownClient(call_id=m.call_id)
        ),
    ],
    ids=["refused", "draining", "no answer", "drops the client at once"],
)
def test_reattach_attempts_come_one_interval_apart_and_log_at_debug(
    restartable_server, capture_kvpoold_logs, monkeypatch, answer
):
    """Whatever a server does with the attach, the client tries again once per
    ``REATTACH_INTERVAL_S``, not at every step. The detach logs one warning, and
    the failed attempts log at debug."""
    caplog = capture_kvpoold_logs
    monkeypatch.setattr("kvpoold.client.client.REATTACH_INTERVAL_S", 0.1)
    server = restartable_server()
    client = KVPooldClient(
        server_address(server),
        "engine-a",
        KV_BYTES_PER_CHUNK,
        attach_timeout_ms=50,
        call_timeout_ms=200,
        submit_timeout_ms=50,
    )
    assert client.attach(rank=None) == REGION
    server.close()
    caplog.clear()
    assert client.lookup("req-1", KEY_A) == "miss"  # notices the drop

    again = restartable_server()
    again.handler = answer
    start = time.monotonic()
    steps = 0
    while time.monotonic() - start < 0.65:
        if client.attached:
            client.lookup(f"req-{steps}", KEY_A)
        client.end_step([])
        steps += 1
        time.sleep(0.005)
    attaches = len(again.of_type(Attach))
    assert 2 <= attaches <= 7, f"{attaches} attaches in {steps} steps"
    # Only detaches warn; a failed attempt logs at debug.
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings and not any("attach" in w for w in warnings), warnings
    client.close()


def test_a_scheduler_whose_first_attach_failed_never_attaches(server, make_client):
    """The workers wait for the server as long as the scheduler, then serve
    without it for good, so a scheduler whose first attach failed does not
    attach once the server is back."""
    client = make_client()
    server.handler = lambda m: Draining(call_id=m.call_id)
    assert client.attach(rank=None) is None

    server.handler = serve_everything
    client._reattach_not_before = 0.0  # past the backoff
    for _ in range(50):
        client.end_step([])
        time.sleep(0.01)
    assert not client.attached
    assert len(server.of_type(Attach)) == 1
