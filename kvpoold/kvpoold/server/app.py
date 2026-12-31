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
engine process has its own DEALER connected to that socket. A message arrives
as the sender's routing id, an empty delimiter and one msgpack payload, and a
reply goes back the same way.

Start: the server builds the pool's records, then takes over the region a
previous instance left if a snapshot from a clean stop describes it (see
``server/snapshot.py``), and otherwise creates and pre-faults a new region.
The region holds ``pool_bytes // kv_bytes_per_chunk`` chunks of the configured
chunk size, and an attach with another chunk size is refused. The server binds
its socket only after all of this, so engines cannot reach it before the pool
exists. Engines that were running under an earlier region do not attach to it:
they serve without the pool until they restart.

Stop: ``serve`` loops until it is told to stop, then drains the messages
already queued and saves the snapshot. ``close`` closes the sockets; the
region's files stay for the next start.
"""

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import NamedTuple

import msgspec
import zmq
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

from kvpoold.api.v1 import (
    HEARTBEAT_IVL_MS,
    HEARTBEAT_TIMEOUT_MS,
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    CommitHits,
    Committed,
    CompleteTransfers,
    Draining,
    FromServer,
    Leave,
    Lookup,
    LookupOk,
    NoSpace,
    NotCommitted,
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
from kvpoold.server.clients import ClientContext
from kvpoold.server.config import ServerConfig
from kvpoold.server.pool import Pool
from kvpoold.server.region import create_region, remove_region_files
from kvpoold.server.snapshot import Segment, Snapshot, SnapshotRefused, segments_of

logger = logging.getLogger(__name__)

PROBES_MISSED_LIMIT = 3
"""How many probes in a row a scheduler may miss before the server treats it as
gone. With the sweep interval, this is longer than a reconnect takes."""
DRAIN_FLUSH_MS = 1000
"""How long ``close()`` waits after a drain for the queued ``Draining`` replies to
be sent."""


class _Start(NamedTuple):
    """What a start serves from: the pool, its region, and the region's segment
    files as the start created or restored them."""

    pool: Pool
    region: ShmFileRegion
    segments: list[Segment]


class KVPooldServer:
    def __init__(self, config: ServerConfig, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self._clock = clock
        self._sweep_interval = min(1.0, config.lease_seconds / 4)
        self._next_sweep = float("-inf")
        self._draining = False
        """Whether ``serve`` has stopped serving new work."""
        self._dump_requested = False
        """Set by ``request_dump``; the serve loop logs ``debug_state`` and clears it."""
        self.attaches = 0
        """Attaches accepted since start: schedulers and workers, first and repeated."""
        self.reclaims_sent = 0
        """``Reclaim`` messages sent since start."""
        self.departures = 0
        """Schedulers found gone by the probes since start."""
        # An unknown cache policy fails the start before any file, the snapshot
        # included, is touched.
        CachePolicyFactory.get_cache_policy_cls(config.cache_policy, config.cache_policy_module_path)
        # A snapshot from a clean stop lets this start keep the region it
        # describes: its files and bytes stay, and the pool's records are
        # restored. Otherwise the pool starts empty with a new region, whose files
        # have new inodes so a late copy into the old region cannot reach them.
        start = self._try_restore()
        if start is None:
            start = self._start_empty()
        self.pool: Pool = start.pool
        self.region: ShmFileRegion = start.region
        self._segments: list[Segment] = start.segments
        """The region's segment files as this instance created or restored them,
        which the snapshot records: another instance may replace the files at
        their paths later."""
        self._client_id_by_identity: dict[bytes, str] = {}
        """Routing id (ZMQ identity) of each client's request-sending connection,
        mapped to the client id. A GPU worker sends nothing after its attach, so
        it has no entry."""

        self._zmq_ctx = zmq.Context()
        self._router = make_zmq_socket(self._zmq_ctx, config.address, zmq.ROUTER, bind=True, linger=0)
        # A send to a routing id with no connection fails instead of being silently
        # dropped, which is how a probe learns that a scheduler is gone.
        self._router.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self._router.setsockopt(zmq.HEARTBEAT_IVL, HEARTBEAT_IVL_MS)
        self._router.setsockopt(zmq.HEARTBEAT_TIMEOUT, HEARTBEAT_TIMEOUT_MS)
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(ToServer)

    @property
    def clients(self) -> dict[str, ClientContext]:
        return self.pool.clients

    def _pool_args(self) -> dict:
        """``Pool``'s constructor arguments that come from the config, beyond the
        chunk count."""
        config = self.config
        return {
            "cache_policy": config.cache_policy,
            "lease_seconds": config.lease_seconds,
            "transfer_timeout_seconds": config.transfer_timeout_seconds,
            "cache_policy_module_path": config.cache_policy_module_path,
        }

    def _try_restore(self) -> _Start | None:
        """Restore the pool and region of a clean stop's snapshot. Returns None when
        there is no snapshot or it is refused. The snapshot is read once: its file
        is removed whatever the outcome, and the start fails with
        ``SnapshotNotRemoved`` if it cannot be."""
        snapshot = Snapshot.load(self.config.region_dir)
        Snapshot.remove(self.config.region_dir)
        if snapshot is None:
            return None
        try:
            snapshot.check_region(self.config.region_dir, self.config.kv_bytes_per_chunk, self.config.num_chunks)
        except (SnapshotRefused, OSError) as refused:
            # A region file that cannot be stat'ed (for example one in a
            # directory without search permission) is a region this start
            # cannot use, not a bug.
            logger.warning("Starting with a new region: %s", refused)
            return None
        try:
            pool = Pool.from_snapshot(snapshot, self._clock(), **self._pool_args())
        except SnapshotRefused as refused:
            logger.warning("Starting with a new region: %s", refused)
            return None
        logger.info(
            "Restored the region: %d chunks of %d bytes in %d files",
            snapshot.num_chunks,
            snapshot.kv_bytes_per_chunk,
            len(snapshot.segments),
        )
        # The files as the snapshot recorded them, not as they are now: another
        # instance may have replaced them since.
        return _Start(pool=pool, region=snapshot.region, segments=snapshot.segments)

    def _start_empty(self) -> _Start:
        """Remove the region files in the directory, and create an empty pool and a
        new, pre-faulted region."""
        config = self.config
        pool = Pool(config.num_chunks, **self._pool_args())
        remove_region_files(config.region_dir)
        region = create_region(config.region_dir, config.num_chunks, config.kv_bytes_per_chunk)
        logger.info(
            "Created the region: %d chunks of %d bytes in %d files",
            region.num_chunks,
            region.kv_bytes_per_chunk,
            len(region.segments),
        )
        return _Start(pool=pool, region=region, segments=segments_of(region))

    # --- Loop ---------------------------------------------------------------

    def serve(self, stop: threading.Event, poll_ms: int = 100) -> None:
        """Serve until ``stop`` is set, then drain the messages already queued
        and save the snapshot."""
        logger.info("pool server serving")
        while not stop.is_set():
            self.poll(poll_ms)
            self.sweep_if_due()
            if self._dump_requested:
                self._dump_requested = False
                logger.info("kvpoold-debug %s", json.dumps(self.debug_state(), sort_keys=True))
        self.drain()
        self.save_snapshot()

    def request_dump(self) -> None:
        """Ask the serve loop to log ``debug_state`` once, between messages. Safe to
        call from a signal handler."""
        self._dump_requested = True

    def debug_state(self) -> dict:
        """What the server holds, for debugging: the pool's chunks, each engine's
        records and the seconds left on their deadlines, and the counters since
        start."""
        now = self._clock()

        def left(at: float | None) -> float | None:
            return None if at is None else round(at - now, 3)

        def client_state(client: ClientContext) -> dict:
            return {
                "session_id": client.session_id,
                "connected": client.client_id in self._client_id_by_identity.values(),
                "probes_missed": client.probes_missed,
                "requests": len(client.requests),
                "commits": {
                    str(call_id): {
                        "keys": len(c.keys),
                        "lease_left": left(c.lease_ends_at),
                        "reclaimed": c.expires_at is not None,
                        "expires_in": left(c.expires_at),
                    }
                    for call_id, c in client.commits.items()
                },
                "loads": {
                    str(call_id): {"keys": len(load.keys), "expires_in": left(load.expires_at)}
                    for call_id, load in client.loads.items()
                },
                "stores": {
                    str(call_id): {
                        "keys": len(st.keys),
                        "lease_left": left(st.lease_ends_at),
                        "reclaimed": st.expires_at is not None,
                        "expires_in": left(st.expires_at),
                    }
                    for call_id, st in client.stores.items()
                },
            }

        manager = self.pool.manager
        free = manager._get_num_free_chunks()
        return {
            "pool": {
                "chunks": self.region.num_chunks,
                "free": free,
                "used": self.region.num_chunks - free,
                "available": manager.get_num_available_chunks(),
            },
            "clients": {client_id: client_state(c) for client_id, c in self.clients.items()},
            "departed": [dict(client_state(c), client_id=c.client_id) for c in self.pool.departed],
            "counters": {
                "attaches": self.attaches,
                "reclaims_sent": self.reclaims_sent,
                "departures": self.departures,
            },
            "draining": self._draining,
        }

    def drain(self) -> None:
        """Handle the messages already queued and serve nothing new after that.
        Notices are applied so the records end consistent, and requests are
        answered ``Draining`` so no engine waits out a call timeout. A message sent
        after the drain may still be in flight; the engine's own call timeout
        covers it."""
        logger.info("pool server draining")
        self._draining = True
        while self.poll(0):
            pass

    def save_snapshot(self) -> None:
        """Write the pool's records beside the region for the next start. A failed
        save is logged, and the next start is empty."""
        try:
            snapshot = self.pool.to_snapshot(self.region, self._segments)
            if snapshot is None:
                logger.warning(
                    'Cache policy "%s" is not snapshotted; the next start is empty', self.config.cache_policy
                )
                return
            snapshot.save(self.config.region_dir)
        except Exception:
            logger.exception("Failed to save the snapshot; the next start is empty")
            return
        logger.info("Saved the snapshot: %d chunks", len(snapshot.chunks))

    def sweep_if_due(self) -> None:
        """Run the pool's sweep if ``_sweep_interval`` has passed, send the
        ``Reclaim`` messages it starts, and probe every attached scheduler."""
        now = self._clock()
        if now < self._next_sweep:
            return
        self._next_sweep = now + self._sweep_interval
        # Log a failed sweep and retry at the next interval, rather than stop the server.
        try:
            self.pool.sweep(now)
            for client_id, call_id in self.pool.reclaims:
                self._send_reclaim(client_id, call_id)
            self._probe_all(now)
        except Exception:
            logger.exception("The sweep failed")

    def _probe_all(self, now: float) -> None:
        """Probe each attached scheduler that holds a commit, a load or a store. One
        whose connection is gone for ``PROBES_MISSED_LIMIT`` probes in a row is moved
        to ``departed``.

        A scheduler that holds nothing is not probed. Detection only frees an
        engine's records sooner, and it has none. A probe is a message the client
        reads only when vLLM calls it, which an idle engine never does: unread probes
        would fill its socket's receive queue, and once it is full libzmq stops
        reading the connection, so the server's heartbeats go unanswered and it
        closes the connection. A scheduler that holds records is mid-request, so it
        reads its socket every step."""
        for identity, client_id in list(self._client_id_by_identity.items()):
            client = self.clients.get(client_id)
            if client is None or client.is_empty:
                continue
            sent = self._send_to(identity, Probe())
            if sent is None:
                continue  # the send queue is full, so the connection is still there
            client.probes_missed = 0 if sent else client.probes_missed + 1
            if client.probes_missed >= PROBES_MISSED_LIMIT:
                logger.warning("Scheduler of %s is gone; holding its records until they expire", client_id)
                del self._client_id_by_identity[identity]
                self.pool.disconnect_client(client_id, now)
                self.departures += 1

    def _send_reclaim(self, client_id: str, call_id: int) -> None:
        """Send a ``Reclaim`` for one of the engine's calls."""
        for identity, served in self._client_id_by_identity.items():
            if served == client_id:
                self._send_to(identity, Reclaim(call_id=call_id))
                self.reclaims_sent += 1
                return
        logger.warning("Could not reclaim %d from %s: it has no request connection", call_id, client_id)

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
            self.sweep_if_due()
            if len(frames) != 3 or frames[1] != b"":
                logger.warning("Dropped a message with a malformed envelope (%d frames)", len(frames))
                continue
            identity, _, payload = frames
            self._handle(identity, payload)
            handled += 1
        # The manager's counters are per batch and reset when read, so read them
        # once per batch.
        # TODO: export these as the server's stats instead of dropping them.
        self.pool.get_stats()
        return handled

    def close(self) -> None:
        """Close the sockets. The region's files stay. After a drain, wait up to
        ``DRAIN_FLUSH_MS`` for the queued ``Draining`` replies to be sent."""
        self._router.close(linger=DRAIN_FLUSH_MS if self._draining else 0)
        self._zmq_ctx.destroy(linger=0)

    # --- Dispatch -----------------------------------------------------------

    def _handle(self, identity: bytes, payload: bytes) -> None:
        try:
            message = self._decoder.decode(payload)
        except (msgspec.DecodeError, msgspec.ValidationError):
            logger.warning("Dropped a message that does not decode", exc_info=True)
            return

        if isinstance(message, Attach):
            # A server that is stopping takes no new attachments, even though it
            # still answers the messages queued before the drain.
            reply = Draining(call_id=message.call_id) if self._draining else self._on_attach(identity, message)
            self._send_to(identity, reply)
            return

        if self._draining and isinstance(message, Request):
            self._send_to(identity, Draining(call_id=message.call_id))
            return

        client = self._client(identity)
        if client is None:
            # Answer requests so the sender learns it is not attached; drop
            # notices from a process that has not attached.
            if isinstance(message, Request):
                self._send_to(identity, UnknownClient(call_id=message.call_id))
            return
        # Any message proves the scheduler's connection is still there.
        client.probes_missed = 0

        try:
            reply = self._serve(client, message)
        except Exception:
            logger.exception("Failed to serve %s from %s", type(message).__name__, client.client_id)
            if not isinstance(message, Request):
                return
            reply = Refused(call_id=message.call_id, reason="the pool server failed to serve it")
        if reply is not None:
            self._send_to(identity, reply)

    def _client(self, identity: bytes) -> ClientContext | None:
        client_id = self._client_id_by_identity.get(identity)
        return self.clients.get(client_id) if client_id is not None else None

    def _send_to(self, identity: bytes, message: FromServer) -> bool | None:
        """Send ``message`` to the connection ``identity`` names. Returns True if
        sent, False if that connection is gone, and None if its send queue is full."""
        try:
            self._router.send_multipart([identity, b"", self._encoder.encode(message)], flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        except zmq.ZMQError as e:
            if e.errno != zmq.EHOSTUNREACH:
                raise
            return False
        return True

    def _serve(self, client: ClientContext, message: ToServer) -> FromServer | None:
        """Handle one message from an attached client. Returns the reply for a
        request, or None for a notice."""
        pool = self.pool
        now = self._clock()
        match message:
            case Lookup():
                result = pool.lookup(client, message.req_id, message.key)
                return LookupOk(call_id=message.call_id, result=result.name.lower())
            case CommitHits():
                chunk_ids = pool.commit_hits(
                    client, message.req_id, message.keys, commit_call_id=message.call_id, now=now
                )
                if chunk_ids is None:
                    return NotCommitted(call_id=message.call_id)
                return Committed(call_id=message.call_id, chunk_ids=chunk_ids)
            case PrepareLoad():
                loaded = pool.prepare_load(
                    client,
                    message.req_id,
                    message.keys,
                    message.positions,
                    commit_call_id=message.commit_call_id,
                    now=now,
                )
                if not loaded:
                    logger.warning("%s loaded keys its commit did not pin; the load was not recorded", client.client_id)
            case PrepareStore():
                stored = pool.prepare_store(
                    client,
                    message.req_id,
                    message.keys,
                    message.positions,
                    store_call_id=message.call_id,
                    trigger=message.trigger,
                    now=now,
                    drain=message.drain,
                )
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
                        pool.complete_store(client, transfer.call_id, transfer.keys, transfer.success)
                    else:
                        # A load's pins are released whether it succeeded or failed.
                        pool.complete_load(client, transfer.call_id, transfer.keys)
            case RequestFinished():
                pool.request_finished(client, message.req_id)
            case Release():
                pool.release(client, message.call_id)
            case Leave():
                self._forget_identity(client.client_id)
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

        # Each engine copies with the chunk size it sends, so an engine with a
        # different size would not line up with the region's chunks.
        if msg.kv_bytes_per_chunk != self.region.kv_bytes_per_chunk:
            return refuse(
                f"a chunk of {msg.kv_bytes_per_chunk} bytes; the pool's chunks are "
                f"{self.region.kv_bytes_per_chunk} bytes (kvpoold's --kv-bytes-per-chunk)"
            )

        if msg.rank is None and msg.client_id in self.pool.clients:
            # A scheduler that attaches again starts a new session, which numbers
            # its call ids from 1 again. Move the old session's records aside so
            # the call ids cannot collide; they are freed at the transfer timeout.
            self.pool.disconnect_client(msg.client_id, self._clock())
        self.pool.attach_client(msg.client_id, msg.session_id if msg.rank is None else "")
        if msg.rank is None:
            self._forget_identity(msg.client_id)
            self._client_id_by_identity[identity] = msg.client_id

        self.attaches += 1
        logger.info("Attached %s (rank %s)", msg.client_id, msg.rank)
        return AttachOk(call_id=msg.call_id, region=self.region)

    def _forget_identity(self, client_id: str) -> None:
        """Stop serving requests on the client's connection, so a new one may take
        over: the client drops its earlier connection when it attaches again."""
        # A node has only a handful of engines, so rebuilding the map is cheaper
        # than keeping a reverse map just for an O(1) removal.
        self._client_id_by_identity = {
            identity: served for identity, served in self._client_id_by_identity.items() if served != client_id
        }
