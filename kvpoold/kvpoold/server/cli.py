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

"""``kvpoold``: run the pool server."""

import argparse
import logging
import signal
import threading

from kvpoold.server.app import KVPooldServer
from kvpoold.server.config import ServerConfig


def parse_args(argv: list[str] | None = None) -> tuple[ServerConfig, str]:
    """The server's config, and the log level, from the command line."""
    parser = argparse.ArgumentParser(
        prog="kvpoold",
        description="The per-node pool server: one CPU KV-cache pool shared by the node's  engines.",
    )
    parser.add_argument("--pool-bytes", type=int, required=True, help="Size of the shared CPU pool.")
    parser.add_argument(
        "--kv-bytes-per-chunk",
        type=int,
        required=True,
        help="Size of one chunk: the kv_bytes_per_chunk every engine on the node attaches with. "
        "An engine that attaches with another size is refused, and its log names the size it sent.",
    )
    parser.add_argument(
        "--address",
        required=True,
        help="ZMQ endpoint to bind, e.g. ipc:///host-shm/kvpoold.sock",
    )
    parser.add_argument(
        "--region-dir",
        required=True,
        help="Directory for the region's files, e.g. /host-shm",
    )
    parser.add_argument(
        "--cache-policy",
        default="lru",
        help="Engine's cache policy for the pool: lru or arc.",
    )
    parser.add_argument(
        "--cache-policy-module-path",
        default=None,
        help="Module to load --cache-policy from when it is not one of the built-in policies "
        "e.g. my_package.my_policy.",
    )
    parser.add_argument(
        "--lease-seconds",
        type=float,
        default=30.0,
        help="How long a commit or store reservation is held before the server asks the client for it "
        "with Reclaim (default: %(default)s).",
    )
    parser.add_argument(
        "--transfer-timeout-seconds",
        type=float,
        default=300.0,
        help="How long a chunk is held for a copy that may still be running: a load, a write, or an "
        "unanswered reclaim (default: %(default)s). Must be at least --lease-seconds.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Level of the server's log.",
    )
    args = parser.parse_args(argv)
    try:
        config = ServerConfig(
            address=args.address,
            region_dir=args.region_dir,
            pool_bytes=args.pool_bytes,
            kv_bytes_per_chunk=args.kv_bytes_per_chunk,
            cache_policy=args.cache_policy,
            cache_policy_module_path=args.cache_policy_module_path,
            lease_seconds=args.lease_seconds,
            transfer_timeout_seconds=args.transfer_timeout_seconds,
        )
    except ValueError as e:
        parser.error(str(e))
    return config, args.log_level


def main(argv: list[str] | None = None) -> None:
    config, log_level = parse_args(argv)

    # The server's loggers are under "kvpoold", which propagates to the root logger.
    logging.basicConfig(
        level=log_level,
        format="%(levelname)s %(asctime)s [%(name)s] %(message)s",
    )

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    server = KVPooldServer(config)
    # SIGUSR1 logs the server's state as one "kvpoold-debug {...}" line.
    signal.signal(signal.SIGUSR1, lambda *_: server.request_dump())
    try:
        server.serve(stop)
    finally:
        server.close()


if __name__ == "__main__":
    main()
