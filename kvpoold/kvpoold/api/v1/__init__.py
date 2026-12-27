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

"""Version 1 of the protocol between engine processes and the pool server."""

from kvpoold.api.v1.messages import (
    HEARTBEAT_IVL_MS,
    HEARTBEAT_TIMEOUT_MS,
    PROTOCOL_VERSION,
    Attach,
    AttachOk,
    CommitHits,
    Committed,
    CompletedTransfer,
    CompleteTransfers,
    Draining,
    FromServer,
    Leave,
    Lookup,
    LookupOk,
    LookupResult,
    NoSpace,
    NotCommitted,
    Notice,
    OffloadKey,
    PrepareLoad,
    PrepareStore,
    Probe,
    Reclaim,
    Refused,
    Release,
    Request,
    RequestFinished,
    StoreSpec,
    StoreTrigger,
    ToServer,
    UnknownClient,
)
from kvpoold.api.v1.region import RegionDescriptor, ShmFileRegion

__all__ = [
    "HEARTBEAT_IVL_MS",
    "HEARTBEAT_TIMEOUT_MS",
    "PROTOCOL_VERSION",
    "Attach",
    "AttachOk",
    "CommitHits",
    "Committed",
    "CompletedTransfer",
    "CompleteTransfers",
    "FromServer",
    "Leave",
    "Lookup",
    "LookupOk",
    "LookupResult",
    "NoSpace",
    "NotCommitted",
    "Notice",
    "OffloadKey",
    "PrepareLoad",
    "PrepareStore",
    "Draining",
    "Probe",
    "Reclaim",
    "Refused",
    "RegionDescriptor",
    "Release",
    "Request",
    "RequestFinished",
    "ShmFileRegion",
    "StoreSpec",
    "StoreTrigger",
    "ToServer",
    "UnknownClient",
]
