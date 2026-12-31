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

"""The snapshot: the pool's records at a clean stop, kept beside the region's files.

The server saves it when it stops after a drain (``Snapshot.save``), and reads
it once at the next start (``Snapshot.load`` then ``Snapshot.remove``, which
fails the start if the file stays). The
region it describes is kept only if the snapshot checks out
(``Snapshot.check_region``) and the pool restores it (``Pool.restore``);
otherwise the next start is empty, with a new region.

Each chunk is one ``ChunkEntry`` holding its ``ref_cnt``: a readable chunk's
pin count, or -1 for one being written. The chunks are in the cache policy's
eviction order, so LRU needs no other state; ``arc`` adds ARC's T1 keys and
ghost lists, and T2 is the chunks not in T1. Free chunk ids are worked out at
restore.

What it leaves out, and why:

- Deadlines, engine ids, call ids, sessions and request positions: they describe
  connections that ended with the old server. The snapshot holds what is held,
  not who holds it.
- The commit/load distinction: a ``PrepareLoad`` sent after the drain is lost,
  so the server cannot know whether a commit's pins are already being loaded.
  Both are restored as pins held until the transfer timeout.
- Write triggers: vLLM's manager does not read a failed store's trigger.
- ARC's per-request state: its requests ended at the restart.
"""

import logging
import os

import msgspec
import vllm
from vllm.v1.kv_offload.cpu.shared_offload_region import REGION_SEGMENTS

from kvpoold.api.v1 import ShmFileRegion
from kvpoold.server.region import REGION_FILE_NAME

logger = logging.getLogger(__name__)

SNAPSHOT_FILE_NAME = "kvpoold.snapshot"
_FILE_MODE = 0o600

VLLM_VERSION = vllm.__version__
"""The vLLM this server runs. The snapshot is usable only by the same vLLM:
the region's segment split and the manager's records are vLLM internals."""


class SnapshotRefused(Exception):
    """The snapshot cannot be used; the message says why."""


class SnapshotNotRemoved(Exception):
    """The snapshot file was read but cannot be deleted, so the start must not go
    on: a later start would restore it."""


class ARCState(msgspec.Struct, frozen=True):
    """The ARC policy's state beyond the chunks: its T1 keys and ghost lists. T2
    is the chunks not in T1. Per-request state is left out: the requests ended at
    the restart."""

    t1: list[bytes]
    b1: list[bytes]
    """Ghost list of the keys evicted from T1, oldest first."""
    b2: list[bytes]
    """Ghost list of the keys evicted from T2, oldest first."""
    target_t1_size: float


class ChunkEntry(msgspec.Struct, array_like=True, frozen=True):
    """One chunk the cache policy holds."""

    key: bytes
    chunk_id: int
    ref_cnt: int
    """-1 while the chunk is being written; n >= 0 for a readable chunk with n
    pins."""


class Segment(msgspec.Struct, array_like=True, frozen=True):
    """One segment file of the described region, with the device and inode the
    file had when the instance created or restored it."""

    path: str
    offset: int
    length: int
    dev: int
    ino: int


def segments_of(region: ShmFileRegion) -> list[Segment]:
    """The region's segments, each with its file's device and inode. Raises
    ``OSError`` if a file is gone."""
    segments = []
    for path, offset, length in region.segments:
        info = os.stat(path)
        segments.append(Segment(path=path, offset=offset, length=length, dev=info.st_dev, ino=info.st_ino))
    return segments


class Snapshot(msgspec.Struct, frozen=True):
    """The pool's records at a clean stop, and the region whose bytes they describe."""

    region_id: bytes
    num_chunks: int
    kv_bytes_per_chunk: int
    segments: list[Segment]
    num_allocated_chunks: int
    chunks: list[ChunkEntry]
    """Every chunk the cache policy holds, in its eviction order."""
    arc: ARCState | None = None
    """ARC's state; None for LRU, whose whole state is the chunks' order."""
    vllm_version: str = ""
    """The version of the vLLM that wrote it. Empty when unknown, which never
    matches the server's vLLM, so such a snapshot is refused."""
    num_segments: int = 0
    """That vLLM's ``REGION_SEGMENTS``. 0 when unknown, so such a snapshot is
    refused."""

    @property
    def region(self) -> ShmFileRegion:
        """The descriptor of the region the snapshot describes."""
        return ShmFileRegion(
            region_id=self.region_id,
            num_chunks=self.num_chunks,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            segments=[(segment.path, segment.offset, segment.length) for segment in self.segments],
        )

    @classmethod
    def load(cls, region_dir: str) -> "Snapshot | None":
        """The snapshot saved in ``region_dir``, or None when there is none, it
        cannot be read, or it does not decode. Only reads: ``remove`` deletes the
        file, and the start calls it right after, so a snapshot is read once."""
        path = os.path.join(region_dir, SNAPSHOT_FILE_NAME)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            return None
        except OSError:
            logger.warning("Ignoring %s: it cannot be read", path, exc_info=True)
            return None
        try:
            return msgspec.msgpack.decode(data, type=cls)
        except (msgspec.DecodeError, msgspec.ValidationError):
            logger.warning("Ignoring %s: it does not decode", path, exc_info=True)
            return None

    @staticmethod
    def remove(region_dir: str) -> None:
        """Delete the snapshot file, if there is one, and the temporary file a save
        that failed partway left.

        Raises ``SnapshotNotRemoved`` when the snapshot file is there and cannot be
        deleted, for example another uid's in ``/dev/shm``: a later start would
        restore it, although this instance may have written over its chunks. A
        temporary file that cannot be deleted is only logged: no start reads it.
        """
        path = os.path.join(region_dir, SNAPSHOT_FILE_NAME)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as e:
            raise SnapshotNotRemoved(f"Could not remove {path}; remove it before starting the server") from e
        temporary = _temporary_path(path)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove %s", temporary, exc_info=True)

    def save(self, region_dir: str) -> None:
        """Write the snapshot to a temporary file and rename it over the previous
        one, so an interrupted write leaves the previous file or none."""
        path = os.path.join(region_dir, SNAPSHOT_FILE_NAME)
        tmp = _temporary_path(path)
        data = msgspec.msgpack.encode(self)
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _FILE_MODE), "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def check_region(self, region_dir: str, kv_bytes_per_chunk: int, num_chunks: int) -> None:
        """Raise ``SnapshotRefused`` unless the snapshot describes the pool's
        region in ``region_dir``: the chunk count and size, and every segment is a
        region file of that directory, the file the snapshot names (same device
        and inode) with the recorded length. The first segment must be
        ``<region_dir>/kvpoold.mmap``.

        It also refuses a snapshot written by another vLLM, or by a vLLM that
        splits the region into another number of segments: the records and the
        segment split are vLLM internals, so the region is only readable by the
        vLLM that wrote it."""
        if self.vllm_version != VLLM_VERSION:
            raise SnapshotRefused(
                f"the snapshot was written by vLLM {self.vllm_version or 'unknown'}, "
                f"not this server's vLLM {VLLM_VERSION}"
            )
        if self.num_segments != REGION_SEGMENTS:
            raise SnapshotRefused(f"the snapshot has {self.num_segments} segments, not this vLLM's {REGION_SEGMENTS}")
        if self.num_chunks != num_chunks:
            raise SnapshotRefused(f"the snapshot has {self.num_chunks} chunks, not {num_chunks}")
        if self.kv_bytes_per_chunk != kv_bytes_per_chunk:
            raise SnapshotRefused(
                f"the snapshot's chunks are {self.kv_bytes_per_chunk} bytes, not {kv_bytes_per_chunk}"
            )
        if not self.segments or self.segments[0].path != os.path.join(region_dir, REGION_FILE_NAME):
            raise SnapshotRefused(f"the snapshot's region is not in {region_dir}")
        for segment in self.segments:
            name = os.path.basename(segment.path)
            if os.path.dirname(segment.path) != region_dir or not (
                name == REGION_FILE_NAME or name.startswith(f"{REGION_FILE_NAME}.")
            ):
                raise SnapshotRefused(f"{segment.path} is not a region file of {region_dir}")
            try:
                info = os.stat(segment.path)
            except FileNotFoundError:
                raise SnapshotRefused(f"{segment.path} is missing") from None
            if info.st_size != segment.length:
                raise SnapshotRefused(f"{segment.path} is {info.st_size} bytes, not {segment.length}")
            if (info.st_dev, info.st_ino) != (segment.dev, segment.ino):
                raise SnapshotRefused(f"{segment.path} is not the file the snapshot wrote")


def _temporary_path(path: str) -> str:
    """Where ``Snapshot.save`` writes before it renames the file into place."""
    return f"{path}.tmp"
