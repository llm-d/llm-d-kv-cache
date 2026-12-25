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

"""A stand-in for one engine process: a DEALER that sends requests and notices
and waits for replies."""

import secrets

import msgspec
import zmq
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_offload.base import make_offload_key

from kvpoold.api.v1 import PROTOCOL_VERSION, Attach, FromServer, Probe, Reclaim

KV_BYTES_PER_CHUNK = 1 << 20

REPLY_TIMEOUT_MS = 10_000


def key(i: int, group: int = 0) -> bytes:
    """vLLM's OffloadKey: a 32-byte block hash and the group index."""
    return make_offload_key(i.to_bytes(32, "big"), group)


class FakeEngineProcess:
    def __init__(self, address: str, session_id: str | None = None) -> None:
        self.session_id = session_id or secrets.token_hex(8)
        """The session this process attaches with, and its connection's routing id."""
        self._ctx = zmq.Context()
        self._dealer = make_zmq_socket(
            self._ctx, address, zmq.DEALER, bind=False, linger=0, identity=self.session_id.encode()
        )
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(FromServer)
        self._next_call_id = 1
        self.reclaims: list[Reclaim] = []
        """The ``Reclaim`` messages the server started, in the order they arrived."""

    def next_call_id(self) -> int:
        call_id = self._next_call_id
        self._next_call_id += 1
        return call_id

    def send(self, message) -> None:
        """Send a message without waiting for a reply."""
        self.send_frames([b"", self._encoder.encode(message)])

    def send_frames(self, frames: list[bytes]) -> None:
        """Send the frames as they are, for a message that is not well formed."""
        self._dealer.send_multipart(frames)

    def receive(self):
        if not self._dealer.poll(REPLY_TIMEOUT_MS, zmq.POLLIN):
            raise TimeoutError("no reply")
        delimiter, payload = self._dealer.recv_multipart()
        assert delimiter == b""
        return self._decoder.decode(payload)

    def request(self, message):
        """Send a request and return its reply.

        A ``Reclaim`` or ``Probe`` may arrive first, since the server sends them
        unprompted: a ``Reclaim`` is kept in ``reclaims``, a ``Probe`` is dropped,
        and the reply is read after."""
        self.send(message)
        reply = self.receive()
        while isinstance(reply, Reclaim | Probe):
            if isinstance(reply, Reclaim):
                self.reclaims.append(reply)
            reply = self.receive()
        assert reply.call_id == message.call_id
        return reply

    def call(self, request_type, **fields):
        """Send a request of ``request_type`` with the next call id; return its reply."""
        return self.request(request_type(call_id=self.next_call_id(), **fields))

    def attach(self, client_id: str, rank: int | None, **fields):
        return self.request(self.attach_message(client_id, rank, **fields))

    def attach_message(
        self,
        client_id: str,
        rank: int | None,
        *,
        version: int = PROTOCOL_VERSION,
        kv_bytes_per_chunk: int = KV_BYTES_PER_CHUNK,
    ) -> Attach:
        return Attach(
            call_id=self.next_call_id(),
            version=version,
            client_id=client_id,
            rank=rank,
            kv_bytes_per_chunk=kv_bytes_per_chunk,
            session_id=self.session_id,
        )

    def close(self) -> None:
        self._dealer.close(linger=0)
        self._ctx.destroy(linger=0)
