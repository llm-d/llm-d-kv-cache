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

import pytest

from kvpoold.client import KVPooldClient
from kvpoold.client import client as client_module

TEST_REATTACH_INTERVAL_S = 0.01
"""The wait between re-attach attempts in tests, so a client re-attaches within a
few steps."""


@pytest.fixture(autouse=True)
def short_reattach_interval(monkeypatch):
    """A short wait between re-attach attempts. A test of the interval sets its own."""
    monkeypatch.setattr(client_module, "REATTACH_INTERVAL_S", TEST_REATTACH_INTERVAL_S)


@pytest.fixture(autouse=True)
def close_every_client(monkeypatch):
    """Close every client a test made, even one whose test failed first.

    A client left open keeps a ZMQ socket in its context, and the garbage
    collector's ``term()`` of that context would then block a later test
    forever."""
    made: list[KVPooldClient] = []
    real_init = KVPooldClient.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(KVPooldClient, "__init__", init)
    yield
    for client in made:
        client.close()
