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

"""The server's command line."""

from dataclasses import fields

import pytest

from kvpoold.server.cli import parse_args
from kvpoold.server.config import ServerConfig

from .fake_engine import KV_BYTES_PER_CHUNK


def default(name: str) -> float:
    return next(field.default for field in fields(ServerConfig) if field.name == name)


def args(*extra: str) -> list[str]:
    return [
        "--pool-bytes",
        str(8 * KV_BYTES_PER_CHUNK),
        "--kv-bytes-per-chunk",
        str(KV_BYTES_PER_CHUNK),
        "--address",
        "ipc:///tmp/kvpoold.sock",
        "--region-dir",
        "/tmp",
        *extra,
    ]


def test_the_lease_flags_default_to_the_config_defaults():
    config, _ = parse_args(args())
    assert config.lease_seconds == default("lease_seconds")
    assert config.transfer_timeout_seconds == default("transfer_timeout_seconds")


def test_the_lease_flags_reach_the_config():
    config, _ = parse_args(args("--lease-seconds", "12.5", "--transfer-timeout-seconds", "45"))
    assert config.lease_seconds == 12.5
    assert config.transfer_timeout_seconds == 45


@pytest.mark.parametrize(
    "flags",
    [
        ("--lease-seconds", "0"),
        ("--lease-seconds", "30", "--transfer-timeout-seconds", "29"),
    ],
    ids=["no lease", "transfer timeout shorter than the lease"],
)
def test_a_lease_the_config_refuses_is_a_command_line_error(flags):
    with pytest.raises(SystemExit) as error:
        parse_args(args(*flags))
    assert error.value.code == 2
