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

"""A pool server serving in a background thread, for the tests that talk to one."""

import threading
from collections.abc import Callable

from kvpoold.server.app import KVPooldServer
from kvpoold.server.config import ServerConfig

POLL_MS = 2
"""How often the serving thread checks for a stop; short, so a stop takes no time."""


class RunningTier:
    def __init__(self, config: ServerConfig, clock: Callable[[], float] | None = None) -> None:
        self.address = config.address
        self.server = KVPooldServer(config, **({} if clock is None else {"clock": clock}))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self.server.serve, args=(self._stop, POLL_MS), daemon=True)
        self._thread.start()
        self._closed = False

    def stop_serving(self) -> None:
        """Stop the serve thread, which drains before it returns, and leave the
        socket open so a test can drain more."""
        if not self._thread.is_alive():
            return
        self._stop.set()
        self._thread.join(timeout=10)

    def stop(self) -> None:
        """Stop serving and close the socket."""
        self.stop_serving()
        if not self._closed:
            self._closed = True
            self.server.close()
