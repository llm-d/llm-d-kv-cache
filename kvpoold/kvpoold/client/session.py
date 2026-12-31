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

"""One engine process's connection to the pool server: a DEALER to its ROUTER.

The DEALER queues messages only while it is connected. While the server is down,
``connected()`` is False, a request returns None at once, and a notice is
dropped: the engine serves without the pool rather than wait on a timeout.

A socket monitor reports when an established connection drops: the server
closed its socket, its process exited, or the heartbeat timed out. ``lost()`` is
True from then on for that session, and a blocking ``call`` stops waiting at
once. The client then opens a new session to the same address and attaches again
on it.
"""

import itertools
import logging
import time
from collections import OrderedDict
from typing import Any

import msgspec
import zmq
from zmq.utils.monitor import recv_monitor_message

from kvpoold.api.v1 import HEARTBEAT_IVL_MS, HEARTBEAT_TIMEOUT_MS, Draining, FromServer, Probe, Reclaim, ToServer

logger = logging.getLogger(__name__)


LEAVE_FLUSH_MS = 1000
"""How long ``close()`` waits for queued messages, such as ``Leave``, to reach the server."""

CALL_POLL_MS = 50
"""How long a blocking ``call`` waits for its reply before it checks the connection
again."""


class Session:
    def __init__(self, address: str, routing_id: bytes) -> None:
        """``routing_id`` names this connection to the server, and stays the same
        when the connection drops and comes back."""
        self._call_ids = itertools.count(1)
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(FromServer)
        self._context = zmq.Context()
        self._dealer = self._context.socket(zmq.DEALER)
        # Set before connect(): queue nothing while no server is connected.
        self._dealer.setsockopt(zmq.IMMEDIATE, 1)
        self._dealer.setsockopt(zmq.LINGER, 0)
        self._dealer.setsockopt(zmq.ROUTING_ID, routing_id)
        self._dealer.setsockopt(zmq.HEARTBEAT_IVL, HEARTBEAT_IVL_MS)
        self._dealer.setsockopt(zmq.HEARTBEAT_TIMEOUT, HEARTBEAT_TIMEOUT_MS)
        # Before connect(), so the monitor sees the first connection too.
        self._monitor = self._dealer.get_monitor_socket(zmq.EVENT_DISCONNECTED)
        self._lost = False
        """Whether an established connection to the server has dropped."""
        self._dealer.connect(address)
        self._deadlines: OrderedDict[int, float] = OrderedDict()
        """The call id of each submitted request whose reply has not been taken, and
        when the reply is given up on, in submit order. ``take_replies`` gives up on
        them in this order too, so a request is given up on no sooner than the
        requests submitted before it, which needs the deadlines to be non-decreasing
        (see ``submit``). ``take_replies`` is the only place a submission is given
        up on."""
        self._replies: dict[int, FromServer] = {}
        """The replies that arrived for those requests, waiting for ``take_replies``."""
        self._reclaims: list[Reclaim] = []
        """``Reclaim`` messages waiting for ``take_reclaims``. They are not replies,
        although each carries the call id of one of the client's calls."""

    def lost(self) -> bool:
        """Whether an established connection to the server has dropped. Does not
        block. Once True, it stays True for this session: the client opens a new
        session and attaches again on it."""
        while not self._lost and self._monitor.poll(0, zmq.POLLIN):
            if recv_monitor_message(self._monitor)["event"] == zmq.EVENT_DISCONNECTED:
                self._lost = True
        return self._lost

    def connected(self, timeout_ms: int = 0) -> bool:
        """Whether a pool server is connected, waiting up to ``timeout_ms`` for one."""
        if self._dealer.closed:
            return False
        return bool(self._dealer.poll(timeout_ms, zmq.POLLOUT))

    def call(self, request_type: type, timeout_ms: int, **fields: Any) -> tuple[int, FromServer | None]:
        """Send a request and return its call id and its reply, which is None if
        none arrives within ``timeout_ms``, or as soon as the connection drops.

        The call id is the one the server records the call under, so a caller whose
        reply did not arrive can ``Release`` what the server holds for it.

        Each request gets its own ``call_id``, so a late reply to an earlier
        request is dropped rather than taken for this one's. Replies to
        submitted requests that arrive while this waits are kept for ``take_replies``.
        """
        call_id = next(self._call_ids)
        if self.lost() or not self.connected(timeout_ms):
            return call_id, None
        if not self._send(request_type(call_id=call_id, **fields)):
            return call_id, None
        deadline = time.monotonic() + timeout_ms / 1000
        while (remaining_ms := int((deadline - time.monotonic()) * 1000)) > 0:
            if not self._dealer.poll(min(remaining_ms, CALL_POLL_MS), zmq.POLLIN):
                if self.lost():
                    break
                continue
            reply = self._receive()
            if reply is None:
                continue
            # A Probe has no call id, and a Reclaim is never a reply, even to a
            # call whose id it carries.
            if not isinstance(reply, Probe | Reclaim) and reply.call_id == call_id:
                return call_id, reply
            self._keep(reply)
        return call_id, None

    def submit(self, request_type: type, timeout_ms: int, **fields: Any) -> int | None:
        """Send a request without waiting for its reply, and return its call id;
        ``take_replies`` gives the reply. None when it is not sent: no server is
        connected, or the connection's send queue is full.

        ``timeout_ms`` bounds how long the reply is kept for, not whether the
        server is alive: the request is given up on, and its reply dropped, once
        it passes. A caller that does not take a reply costs this session nothing
        past the deadline.

        Pass no shorter a timeout than the submission before it: ``take_replies``
        gives up on submissions in submit order, so a shorter one would wait behind
        an earlier, longer one.
        """
        call_id = next(self._call_ids)
        if not self.connected(0):
            return None
        if not self._send(request_type(call_id=call_id, **fields)):
            return None
        self._deadlines[call_id] = time.monotonic() + timeout_ms / 1000
        return call_id

    def take_replies(self) -> dict[int, FromServer | None]:
        """Without blocking: each submitted request that is settled, by call id, to
        its reply if it arrived or None once its deadline passed. A settled
        request is forgotten: no call after this one returns it.

        A reply wins over the deadline: it is used even when it arrived after the
        deadline passed but before this call. Every submission is settled here,
        so a caller that waits on a reply eventually learns that its request will
        never be answered."""
        self._drain()
        settled: dict[int, FromServer | None] = dict(self._replies)
        self._replies.clear()
        for call_id in settled:
            # A Draining is kept even for a call that has no deadline: a blocking
            # call that timed out before it arrived.
            self._deadlines.pop(call_id, None)
        now = time.monotonic()
        while self._deadlines:
            call_id, deadline = next(iter(self._deadlines.items()))
            if deadline > now:
                break
            del self._deadlines[call_id]
            settled[call_id] = None
        return settled

    def take_reclaims(self) -> list[Reclaim]:
        """The ``Reclaim`` messages received since the last call, in order. Does not
        block."""
        self._drain()
        reclaims, self._reclaims = self._reclaims, []
        return reclaims

    def notify(self, notice: ToServer) -> None:
        """Send a notice, which gets no reply. It is dropped while no server is connected."""
        if not self._send(notice):
            logger.debug("Dropped %s: no pool server is connected", type(notice).__name__)

    def close(self, *, linger_ms: int = LEAVE_FLUSH_MS) -> None:
        """Close the connection, after up to ``linger_ms`` for queued messages to
        go out. A lost connection flushes nothing, and the close still returns
        within ``linger_ms``."""
        self._deadlines.clear()
        self._replies.clear()
        self._reclaims.clear()
        if self._dealer.closed:
            return
        self._dealer.disable_monitor()
        self._monitor.close(linger=0)
        self._dealer.close(linger=linger_ms)
        self._context.term()

    def _drain(self) -> None:
        """Keep the reply to every submitted request that has arrived, without
        blocking."""
        while self._dealer.poll(0, zmq.POLLIN):
            reply = self._receive()
            if reply is not None:
                self._keep(reply)

    def _keep(self, reply: FromServer) -> None:
        """Keep a reply to a submitted request for ``take_replies``, and drop any other: a
        late reply to a ``call`` that timed out, or to a submitted request that
        has been given up on.

        A ``Reclaim`` is set aside for ``take_reclaims``, never taken as a reply,
        even when its call id matches a pending request. A ``Probe`` is dropped.
        ``Draining`` is kept whichever call id it names: the client has to detach
        for it, even when it answers a call that already got its own reply."""
        if isinstance(reply, Probe):
            return
        if isinstance(reply, Reclaim):
            self._reclaims.append(reply)
            return
        if isinstance(reply, Draining):
            self._replies[reply.call_id] = reply
            return
        if reply.call_id in self._deadlines:
            self._replies[reply.call_id] = reply

    def _send(self, message: ToServer) -> bool:
        try:
            self._dealer.send_multipart([b"", self._encoder.encode(message)], flags=zmq.NOBLOCK)
        except zmq.Again:
            return False
        return True

    def _receive(self) -> FromServer | None:
        frames = self._dealer.recv_multipart()
        if len(frames) != 2 or frames[0] != b"":
            logger.warning("Dropped a reply with a malformed envelope (%d frames)", len(frames))
            return None
        try:
            return self._decoder.decode(frames[1])
        except (msgspec.DecodeError, msgspec.ValidationError):
            logger.warning("Dropped a reply that does not decode")
            return None
