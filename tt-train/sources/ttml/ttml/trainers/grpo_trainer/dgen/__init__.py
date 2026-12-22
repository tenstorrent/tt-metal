# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated weight staging, transfer bridge, and HTTP rollout sources for GRPO training."""

from .agent_harness import AgentHarnessClient, AgentHarnessRuntime, safe_eval_calc
from .agent_orchestrator import AgentOrchestratorRuntime, parse_first_tool_call
from .blaze_decode_weight_sender import LlamaBlazeDecodeKvmWeightSender, pack_entry_bytes
from .dgen_async_rollout_batch_source import DGenAsyncRolloutBatchSource, DGenAsyncSyncStats
from .dgen_rollout_batch_source import DGenRolloutBatchSource, DGenSyncStats, wait_for_worker_ready
from .frontend_client import (
    build_generate_endpoint_and_payload,
    generate_tokens,
    parse_generate_response,
    resolve_frontend_kind,
)
from .http_client import http_json, wait_for_http_health
from .kvm_weight_bridge import KvmWeightReceiver, KvmWeightSender, MultiPoolKvmWeightSender, WeightTransferStats
from .llama_pd_disagg import (
    LLAMA31_KV_CONFIG_NAMES,
    Llama31PDClusterSpec,
    LlamaPrefillWeightControlRuntime,
    PrefillWeightControlHandle,
    build_llama31_blaze_decode_cmd,
    build_llama31_dynamo_decode_config,
    build_llama31_dynamo_prefill_config,
    build_llama31_prefill_runner_env,
    build_llama_prefill_staging_manifest,
    extract_llama_prefill_weight_dict,
    llama31_decode_kv_contract,
    llama31_prefill_kv_contract,
    maybe_start_prefill_weight_control_from_env,
    pack_hf_weights_for_llama_prefill,
    start_prefill_weight_control_server,
)
from .pd_weight_coordinator import (
    KVMigrationContract,
    PDPoolMember,
    PDWeightCoordinator,
    build_dual_table_kvm_env,
    start_pd_coordinator_server,
    validate_kv_migration_contract,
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
    "KVMigrationContract",
    "KvmWeightReceiver",
    "KvmWeightSender",
    "LLAMA31_KV_CONFIG_NAMES",
    "Llama31PDClusterSpec",
    "LlamaBlazeDecodeKvmWeightSender",
    "LlamaPrefillWeightControlRuntime",
    "MultiPoolKvmWeightSender",
    "PDPoolMember",
    "PDWeightCoordinator",
    "PrefillWeightControlHandle",
    "WeightTableSummary",
    "WeightTransferStats",
    "allocate_weight_pads",
    "build_dual_table_kvm_env",
    "build_generate_endpoint_and_payload",
    "build_llama31_blaze_decode_cmd",
    "build_llama31_dynamo_decode_config",
    "build_llama31_dynamo_prefill_config",
    "build_llama31_prefill_runner_env",
    "build_llama_prefill_staging_manifest",
    "build_weight_kv_chunk_table",
    "extract_llama_prefill_weight_dict",
    "extract_weight_manifest",
    "generate_tokens",
    "http_json",
    "llama31_decode_kv_contract",
    "llama31_prefill_kv_contract",
    "maybe_start_prefill_weight_control_from_env",
    "pack_hf_weights_for_llama_prefill",
    "parse_first_tool_call",
    "parse_generate_response",
    "resolve_frontend_kind",
    "safe_eval_calc",
    "start_pd_coordinator_server",
    "start_prefill_weight_control_server",
    "validate_kv_migration_contract",
    "validate_weight_tensor",
    "wait_for_http_health",
    "wait_for_worker_ready",
]
