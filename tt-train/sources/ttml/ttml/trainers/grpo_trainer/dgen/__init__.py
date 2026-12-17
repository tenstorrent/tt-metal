# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated weight staging, transfer bridge, and HTTP rollout sources for GRPO training."""

from .agent_harness import AgentHarnessClient, AgentHarnessRuntime, safe_eval_calc
from .agent_orchestrator import AgentOrchestratorRuntime, parse_first_tool_call
from .dgen_async_rollout_batch_source import DGenAsyncRolloutBatchSource, DGenAsyncSyncStats
from .dgen_rollout_batch_source import DGenRolloutBatchSource, DGenSyncStats, wait_for_worker_ready
from .frontend_client import (
    build_generate_endpoint_and_payload,
    generate_tokens,
    parse_generate_response,
    resolve_frontend_kind,
)
from .http_client import http_json, wait_for_http_health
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
    "WeightTableSummary",
    "WeightTransferStats",
    "allocate_weight_pads",
    "build_dual_table_kvm_env",
    "build_generate_endpoint_and_payload",
    "build_weight_kv_chunk_table",
    "extract_weight_manifest",
    "generate_tokens",
    "http_json",
    "parse_first_tool_call",
    "parse_generate_response",
    "resolve_frontend_kind",
    "safe_eval_calc",
    "start_pd_coordinator_server",
    "validate_weight_tensor",
    "wait_for_http_health",
    "wait_for_worker_ready",
]
