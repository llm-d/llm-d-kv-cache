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

"""Every protocol message survives msgspec's msgpack encoder and the decoder of the
side that receives it."""

import msgspec
import pytest

from kvpoold.api.v1 import (
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    FromServer,
    Leave,
    Lookup,
    LookupOk,
    NoSpace,
    NotCommitted,
    PrepareLoad,
    PrepareStore,
    Refused,
    RegionDescriptor,
    Release,
    RequestFinished,
    ShmFileRegion,
    StoreSpec,
    ToServer,
    UnknownClient,
)

KEY_A = b"\x01" * 32 + b"\x00\x00\x00\x00"
KEY_B = b"\x02" * 32 + b"\x00\x00\x00\x01"

REGION = ShmFileRegion(
    region_id=b"region-1",
    num_chunks=4,
    kv_bytes_per_chunk=2 << 20,
    segments=[
        ("/host-shm/kvpoold.mmap", 0, 4 << 20),
        ("/host-shm/kvpoold.mmap.1", 4 << 20, 4 << 20),
    ],
)

TO_SERVER = [
    Attach(call_id=1, version=PROTOCOL_VERSION, client_id="engine-0", rank=3, kv_bytes_per_chunk=2 << 20),
    Attach(call_id=2, version=PROTOCOL_VERSION, client_id="engine-0", rank=None, kv_bytes_per_chunk=2 << 20),
    Attach(call_id=7, version=PROTOCOL_VERSION, client_id="engine-1", rank=0, kv_bytes_per_chunk=1),
    Lookup(call_id=3, req_id="req-1", key=KEY_A),
    PrepareStore(call_id=5, req_id="req-2", keys=[KEY_A, KEY_B], positions=[16, None], trigger="on_compute"),
    PrepareStore(call_id=6, req_id="req-3", keys=[KEY_A], positions=[None], trigger="on_handoff", drain=True),
    PrepareLoad(req_id="req-1", keys=[KEY_A, KEY_B], positions=[16, None], commit_call_id=4),
    CompleteTransfers(transfers=[]),
    CompleteTransfers(
        transfers=[
            CompletedTransfer(keys=[KEY_A], store=False, success=True),
            CompletedTransfer(keys=[KEY_B], store=True, success=False),
            CompletedTransfer(keys=[KEY_A, KEY_B], store=True, success=True),
        ]
    ),
    RequestFinished(req_id="req-1"),
    Release(call_id=4),
    Leave(),
]

FROM_SERVER = [
    AttachOk(call_id=1, region=REGION),
    Refused(call_id=2, reason="protocol version 2; this pool server speaks 1"),
    LookupOk(call_id=3, result="hit_pending"),
    Committed(call_id=4, chunk_ids=[0, 3]),
    NotCommitted(call_id=8),
    StoreSpec(call_id=5, keys_to_store=[KEY_B], chunk_ids=[2], keys_to_retry=[KEY_A]),
    NoSpace(call_id=6),
    UnknownClient(call_id=9),
]

ENCODER = msgspec.msgpack.Encoder()
SERVER = msgspec.msgpack.Decoder(ToServer)
CLIENT = msgspec.msgpack.Decoder(FromServer)


@pytest.mark.parametrize("message", TO_SERVER, ids=lambda m: type(m).__name__)
def test_to_server_round_trip(message):
    decoded = SERVER.decode(ENCODER.encode(message))
    assert type(decoded) is type(message)
    assert decoded == message


@pytest.mark.parametrize("message", FROM_SERVER, ids=lambda m: type(m).__name__)
def test_from_server_round_trip(message):
    decoded = CLIENT.decode(ENCODER.encode(message))
    assert type(decoded) is type(message)
    assert decoded == message


def test_extra_trailing_elements_of_a_message_are_ignored():
    tag = RequestFinished.__struct_config__.tag
    long = msgspec.msgpack.encode([tag, "req-1", "extra"])
    assert SERVER.decode(long) == RequestFinished(req_id="req-1")


def test_extra_trailing_elements_of_a_transfer_are_ignored():
    tag = CompleteTransfers.__struct_config__.tag
    long = msgspec.msgpack.encode([tag, [[[KEY_A], True, False, None, "extra"]]])
    assert SERVER.decode(long) == CompleteTransfers(
        transfers=[CompletedTransfer(keys=[KEY_A], store=True, success=False)]
    )


def test_an_attach_without_kv_bytes_per_chunk_does_not_decode():
    encoded = msgspec.msgpack.encode([Attach.__struct_config__.tag, 1, PROTOCOL_VERSION, "engine-0", None])
    with pytest.raises(msgspec.ValidationError):
        SERVER.decode(encoded)


def test_region_descriptor_is_abstract():
    with pytest.raises(TypeError):
        RegionDescriptor(region_id=b"r", num_chunks=1, kv_bytes_per_chunk=4096)


def test_each_side_rejects_the_other_sides_messages():
    with pytest.raises(msgspec.ValidationError):
        SERVER.decode(ENCODER.encode(LookupOk(call_id=1, result="hit")))
    with pytest.raises(msgspec.ValidationError):
        CLIENT.decode(ENCODER.encode(Leave()))


def test_the_protocol_is_version_1():
    """A tripwire: a change to the wire format bumps the version, and this test with it."""
    assert PROTOCOL_VERSION == 1


def test_the_protocol_does_not_import_vllm():
    """The wire protocol is importable by engines and tools that do not have vLLM."""
    import subprocess
    import sys

    code = "import sys, kvpoold.api.v1; sys.exit('vllm' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
