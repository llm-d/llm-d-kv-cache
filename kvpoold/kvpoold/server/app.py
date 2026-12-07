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

"""The pool server's request loop.

One thread serves every engine on the node through one ROUTER socket. Each
engine process has a DEALER to it. As in vLLM's CPU EC connector, a message
arrives as the sender's identity (routing id), an empty delimiter and one msgpack payload,
and a reply goes back the same way.

The first worker's attach creates and pre-faults the region before it is
answered, so that reply can take as long as pre-faulting the pool; engines wait
for it. The region's size in chunks comes from the pool's bytes and that
worker's ``kv_bytes_per_chunk``.

Start and stop: at start, the server removes the region files an earlier
instance left in the region directory, and the pool starts empty with no
region. Engines that hold the earlier instance's region must be restarted. The
server's ``serve`` loops until it is told to stop, and ``close`` closes the
sockets; the region's files stay.
"""

import logging
import threading

import msgspec
import zmq
from vllm.utils.network_utils import make_zmq_socket

from kvpoold.api.v1 import (
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    CommitHits,
    Committed,
    CompleteTransfers,
    FromServer,
    Leave,
    LoadSpec,
    Lookup,
    LookupOk,
    NoSpace,
    NotCommitted,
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
from kvpoold.server.clients import ClientContext
from kvpoold.server.config import ServerConfig
from kvpoold.server.pool import Pool
from kvpoold.server.region import create_region, remove_region_files

logger = logging.getLogger(__name__)


class KVPooldServer:
    def __init__(self, config: ServerConfig) -> None:
        Pool.validate_config(config.cache_policy, config.cache_policy_module_path)
        self.config = config

        self.region: ShmFileRegion | None = None
        """None until the first worker's attach creates it."""
        self.pool: Pool | None = None
        """None until the region exists."""
        self._client_id_by_identity: dict[bytes, str] = {}
        """Each attached scheduler's routing id (zmq identity), to its client id.
        A GPU worker sends nothing after its attach, so it has no entry."""
        # A new instance starts a new region, so the files of an earlier one are of no use.
        remove_region_files(self.config.region_dir)

        self._zmq_ctx = zmq.Context()
        self._router = make_zmq_socket(self._zmq_ctx, config.address, zmq.ROUTER, bind=True, linger=0)
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(ToServer)

    @property
    def clients(self) -> dict[str, ClientContext]:
        return self.pool.clients if self.pool is not None else {}

    # --- Loop ---------------------------------------------------------------

    def serve(self, stop: threading.Event, poll_ms: int = 100) -> None:
        """Serve until ``stop`` is set."""
        logger.info("pool server serving")
        while not stop.is_set():
            self.poll(poll_ms)
            # No sweep, no drain, no snapshot in phase 0.

    def poll(self, timeout_ms: int) -> int:
        """Wait up to ``timeout_ms`` for messages, handle every pending one, and
        return how many were handled."""
        if not self._router.poll(timeout_ms, zmq.POLLIN):
            return 0
        handled = 0
        while True:
            try:
                frames = self._router.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(frames) != 3 or frames[1] != b"":
                logger.warning("Dropped a message with a malformed envelope (%d frames)", len(frames))
                continue
            identity, _, payload = frames
            self._handle(identity, payload)
            handled += 1
        # The manager's counters are per batch and are reset when they are read,
        # so read them once a batch.
        # TODO: export these as the server's stats instead of dropping them.
        if self.pool is not None:
            self.pool.get_stats()
        return handled

    def close(self) -> None:
        """Close the sockets. The region's files stay."""
        self._router.close(linger=0)
        self._zmq_ctx.destroy(linger=0)

    # --- Dispatch -----------------------------------------------------------

    def _handle(self, identity: bytes, payload: bytes) -> None:
        try:
            message = self._decoder.decode(payload)
        except (msgspec.DecodeError, msgspec.ValidationError):
            logger.warning("Dropped a message that does not decode", exc_info=True)
            return

        if isinstance(message, Attach):
            self._reply(identity, self._on_attach(identity, message))
            return

        client = self._client(identity)
        if client is None:
            # Requests are answered so the sender knows it is not attached;
            # notices from a process that has not attached are dropped.
            if isinstance(message, Request):
                self._reply(identity, UnknownClient(call_id=message.call_id))
            return

        try:
            reply = self._serve(client, message)
        except Exception:
            logger.exception("Failed to serve %s from %s", type(message).__name__, client.client_id)
            if not isinstance(message, Request):
                return
            reply = Refused(call_id=message.call_id, reason="the pool server failed to serve it")
        if reply is not None:
            self._reply(identity, reply)

    def _client(self, identity: bytes) -> ClientContext | None:
        client_id = self._client_id_by_identity.get(identity)
        return self.clients.get(client_id) if client_id is not None else None

    def _reply(self, identity: bytes, reply: FromServer) -> None:
        self._router.send_multipart([identity, b"", self._encoder.encode(reply)])

    def _serve(self, client: ClientContext, message: ToServer) -> FromServer | None:
        """Serve one message from an attached client; return the reply to a
        request, or None for a notice."""
        pool = self.pool
        assert pool is not None
        match message:
            case Lookup():
                result = pool.lookup(client, message.req_id, message.key)
                return LookupOk(call_id=message.call_id, result=result.name.lower())
            case CommitHits():
                if pool.commit_hits(client, message.req_id, message.keys):
                    return Committed(call_id=message.call_id)
                return NotCommitted(call_id=message.call_id)
            case PrepareLoad():
                chunk_ids = pool.prepare_load(client, message.req_id, message.keys, message.positions)
                if chunk_ids is None:
                    return Refused(call_id=message.call_id, reason="a key to load was not committed by this client")
                return LoadSpec(call_id=message.call_id, chunk_ids=chunk_ids)
            case PrepareStore():
                stored = pool.prepare_store(client, message.req_id, message.keys, message.positions)
                if stored is None:
                    return NoSpace(call_id=message.call_id)
                keys_to_store, chunk_ids, keys_to_retry = stored
                return StoreSpec(
                    call_id=message.call_id,
                    keys_to_store=keys_to_store,
                    chunk_ids=chunk_ids,
                    keys_to_retry=keys_to_retry,
                )
            case CompleteTransfers():
                for transfer in message.transfers:
                    if transfer.store:
                        pool.complete_store(client, transfer.keys, transfer.success)
                    else:
                        # A failed load is released as a done one.
                        pool.complete_load(client, transfer.keys)
            case RequestFinished():
                pool.request_finished(client, message.req_id)
            case ReleaseHits():
                pool.release_hits(client, message.hits)
            case Leave():
                if client.scheduler is not None:
                    self._client_id_by_identity.pop(client.scheduler, None)
                pool.detach_client(client.client_id)
                logger.info("%s left", client.client_id)
        return None

    # --- Attach -------------------------------------------------------------

    def _on_attach(self, identity: bytes, msg: Attach) -> FromServer:
        def refuse(reason: str) -> Refused:
            logger.warning("Refused attach from %s (rank %s): %s", msg.client_id, msg.rank, reason)
            return Refused(call_id=msg.call_id, reason=reason)

        if msg.version != PROTOCOL_VERSION:
            return refuse(f"protocol version {msg.version}; this pool server speaks {PROTOCOL_VERSION}")

        # A GPU worker attaches once and keeps no connection, so a scheduler is
        # let in whenever the pool exists.
        if msg.rank is None and self.region is None:
            return refuse("no GPU worker has attached, so the pool does not exist yet")

        reason = self._check_layout(msg)
        if reason is not None:
            return refuse(reason)
        assert self.region is not None and self.pool is not None

        context = self.pool.attach_client(msg.client_id)
        if msg.rank is None:
            if context.scheduler is not None:
                self._client_id_by_identity.pop(context.scheduler, None)
            context.scheduler = identity
            self._client_id_by_identity[identity] = msg.client_id

        logger.info("Attached %s (rank %s)", msg.client_id, msg.rank)
        return AttachOk(call_id=msg.call_id, region=self.region)

    def _check_layout(self, msg: Attach) -> str | None:
        """Fix the pool's layout on the first attach, by creating the pool and its
        region; return why this attach does not fit that layout, or None. A failed
        first attach creates nothing, so the next first attach tries again."""
        if self.region is not None:
            # The region's files are sized for the first worker's chunks, and every
            # engine copies with the chunk size it sends, so one that copies in a
            # different size would not line up with the region's chunks.
            if msg.kv_bytes_per_chunk != self.region.kv_bytes_per_chunk:
                return (
                    f"a chunk of {msg.kv_bytes_per_chunk} bytes; the pool's chunks are "
                    f"{self.region.kv_bytes_per_chunk} bytes"
                )
            return None
        try:
            num_chunks = self.config.pool_bytes // msg.kv_bytes_per_chunk
            if num_chunks < 1:
                raise ValueError(
                    f"a pool of {self.config.pool_bytes} bytes holds no chunk of {msg.kv_bytes_per_chunk} bytes"
                )
            # The records first: a cache policy that cannot start costs no pre-fault.
            pool = Pool(
                num_chunks,
                self.config.cache_policy,
                cache_policy_module_path=self.config.cache_policy_module_path,
            )
            region = create_region(self.config.region_dir, num_chunks, msg.kv_bytes_per_chunk)
        except Exception as e:
            logger.exception("Could not create the pool")
            return f"the pool could not be created: {e}"
        # Set together: the server has a pool exactly when it has a region.
        self.region, self.pool = region, pool
        logger.info(
            "Created the region: %d chunks of %d bytes in %d files",
            region.num_chunks,
            region.kv_bytes_per_chunk,
            len(region.segments),
        )
        return None
