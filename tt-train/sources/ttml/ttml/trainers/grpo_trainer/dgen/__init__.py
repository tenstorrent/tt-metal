# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""TT-D-Gen integration for GRPO RL training (zero-MPI weight & rollout transport).

- :mod:`.weight_table`: maps fixed-address DRAM-interleaved weight staging pads
  onto ``ttnn.experimental.disaggregation.KvChunkAddressTable`` protobufs so
  unmodified ``tt-d-gen`` ``kv_manager`` transfers model weights directly chip-to-chip
  via DRISC ``DmkDeviceIO`` + Mooncake ``TransferEngine``.
- :mod:`.kvm_weight_bridge`: sender/receiver weight bridge using ``kv_manager``
  ``POST /migrate`` with double-buffered receiver slots (``num_slots = 2``).
- :mod:`.dgen_rollout_batch_source`: ``RolloutBatchSource`` talking to an
  SGLang-compatible HTTP rollout worker (Python Cut 0 or C++ ``sglang_worker``)
  for token IDs + scalar behavior logprobs and ``KvmWeightSender`` for weights.
"""

from .agent_harness import AgentHarnessClient, AgentHarnessRuntime, safe_eval_calc
from .agent_orchestrator import AgentOrchestratorRuntime, parse_first_tool_call
from .dgen_async_rollout_batch_source import DGenAsyncRolloutBatchSource, DGenAsyncSyncStats
from .dgen_rollout_batch_source import DGenRolloutBatchSource, DGenSyncStats
from .frontend_client import (
    VALID_FRONTEND_KINDS,
    build_generate_endpoint_and_payload,
    generate_tokens,
    parse_generate_response,
    resolve_frontend_kind,
)
from .kvm_weight_bridge import KvmWeightReceiver, KvmWeightSender, WeightTransferStats
from .pd_weight_coordinator import (
    PDPoolMember,
    PDWeightCoordinator,
    build_dual_table_kvm_env,
    start_pd_coordinator_server,
)
from .weight_table import (
    DEFAULT_MAX_CHUNK_BYTES,
    WeightTableSummary,
    allocate_weight_pads,
    build_weight_kv_chunk_table,
    extract_weight_manifest,
    validate_weight_tensor,
)

__all__ = [
    "AgentHarnessClient",
    "AgentHarnessRuntime",
    "AgentOrchestratorRuntime",
    "DEFAULT_MAX_CHUNK_BYTES",
    "DGenAsyncRolloutBatchSource",
    "DGenAsyncSyncStats",
    "DGenRolloutBatchSource",
    "DGenSyncStats",
    "KvmWeightReceiver",
    "KvmWeightSender",
    "PDPoolMember",
    "PDWeightCoordinator",
    "VALID_FRONTEND_KINDS",
    "WeightTableSummary",
    "WeightTransferStats",
    "allocate_weight_pads",
    "build_dual_table_kvm_env",
    "build_generate_endpoint_and_payload",
    "build_weight_kv_chunk_table",
    "extract_weight_manifest",
    "generate_tokens",
    "parse_first_tool_call",
    "parse_generate_response",
    "resolve_frontend_kind",
    "safe_eval_calc",
    "start_pd_coordinator_server",
    "validate_weight_tensor",
]
