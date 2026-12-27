#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# Use the shared launcher's physical tray map for the two independent 4x4 stages.
set -euo pipefail
: "${M5_CHECKPOINT:?Set the path to the Flash checkpoint}"
: "${TT_D_GEN_HOME:?Set the path to tt-d-gen}"
: "${1:?Provide a new output directory}"
mkdir -- "$1"
results="$(realpath "$1")"
# Donor collection instantiates every adapter. Only Flash should see this checkpoint.
unset PREFILL_HF_MODEL
export M5_CHECKPOINT="$(realpath "$M5_CHECKPOINT")"
export TT_D_GEN_HOME="$(realpath "$TT_D_GEN_HOME")"
cd "$(dirname "$0")/../../../../.."
export TT_METAL_HOME="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
pkg=models/demos/deepseek_v3_d_p/tests/mistral_5_flash
donor=models/demos/deepseek_v3_d_p/tests
common=models/demos/common/prefill/tests
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD > "$results/commit"
    git status --porcelain > "$results/tree"
else
    # The CI worker may receive an unpacked artifact without a Git directory.
    echo "${GITHUB_SHA:?Provide the build revision for an unpacked checkout}" > "$results/commit"
    echo "Unpacked artifact, Git status unavailable" > "$results/tree"
fi
run_suite() {
    local name=$1 required=$2
    shift 2
    echo "Running $name"
    "$@" -sxq --junitxml="$results/$name.xml" 2>&1 | tee "$results/$name.log"
    python - "$results/$name.xml" "$required" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
if not cases or any(case.find(tag) is not None for case in cases for tag in ("skipped", "error", "failure")):
    raise SystemExit("The qualification suite requires all selected tests to pass")
for group in sys.argv[2].split():
    if not any(group in case.get("classname", "").split(".") for case in cases):
        raise SystemExit(f"No cases from {group} in {sys.argv[1]}")
print(f"Verified {len(cases)} cases in {sys.argv[1]}")
PY
}
# Keep one pytest process per device configuration. Check each constituent suite in the XML.
run_suite host "host test_producer test_dsa_qkv test_sparse_transition test_moe_block_ffn_packing test_flat_routed_expert_host test_flat_gather test_kv_chunk_table test_prefill_chunk test_prefill_producer_forwards test_prefill_runner_forwards test_glm_packed_cache_slots test_kda_migration_stages" python -m pytest \
    "$pkg/host" tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/test_flat_routed_expert_host.py \
    "$donor/moe_block/test_routed_weights.py" "$donor/moe_block/test_moe_block_ffn_packing.py" "$donor/moe_block/test_flat_gather.py::test_batch_sources" "$donor/test_kv_chunk_table.py" \
    "$common/test_prefill_chunk.py::test_packed_pipeline" "$common/test_prefill_producer_forwards.py::test_4x4_producer" \
    "$common/test_prefill_runner_forwards.py::test_default_output_hook_keeps_last_kv_layer" \
    "$donor/test_glm_packed_cache_slots.py::test_packed_cache_slots_match_runtime" \
    "$donor/kimi_k3/test_kda_migration_stages.py::test_adapter_answers_match_the_published_table"
TT_VISIBLE_DEVICES=0 run_suite local "test_flat_routed_expert_weights test_flat_routed_expert test_sparse_sdpa test_prepare_chunk_recurrence test_residual_mix test_state_transfer" python -m pytest \
    tests/ttnn/integration_tests/deepseek_moe/test_flat_routed_expert_weights.py \
    tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/test_flat_routed_expert.py \
    tests/ttnn/unit_tests/operations/sdpa/test_sparse_sdpa.py \
    tests/ttnn/integration_tests/kda/test_prepare_chunk_recurrence.py \
    tests/ttnn/unit_tests/operations/experimental/transformer/test_residual_mix.py tests/ttnn/integration_tests/kda/test_state_transfer.py \
    -k "mistral_5_flash or relu2_softcap_activation or scaled_fp8_kv or multi_update or residual_mix or state_transfer"
run_half() {
    local half=$1
    export M5_RANK=$2
    local trace="$pkg/layers/test_trace.py"
    local traces=("$trace::test_trace" "$trace::test_f1_tail_dispatch")
    if [[ $2 == 1 ]]; then traces=("$trace::test_packed_trace" "$pkg/layers/test_layer.py::test_terminal_state_matches_full_layer"); fi
    run_suite "$half-blocks" \
        "test_qkv_convolution_exchange test_summarize_chunk_recurrence_mesh test_relay_chunk_scan test_flat_gather test_moe_block_models test_ffn test_sparse_mla test_dynamic_trace test_rmsnorm test_migration_device test_trace test_layer" \
        bash "$donor/run_4x4_stage_tests.sh" --half "$half" -- \
        "$donor/kda/layer/test_dynamic_trace.py::test_flash_gdp_relay_trace" \
        "$donor/pcc/test_rmsnorm.py::test_flash_wide_norm_staging" \
        "$donor/kda/components/test_qkv_convolution_exchange.py" \
        tests/ttnn/integration_tests/kda/test_summarize_chunk_recurrence_mesh.py \
        "$donor/kda/components/test_relay_chunk_scan.py" \
        "$donor/moe_block/test_flat_gather.py::test_flat_gather_device" \
        "$donor/moe_block/test_moe_block_models.py::test_moe_block_accuracy" \
        "$donor/moe_block/test_moe_block_models.py::test_head_plan_weight_traffic" \
        "$donor/moe_block/test_moe_block_models.py::test_moe_block_chunk_switch" \
        "$donor/pcc/test_ffn.py::test_ffn_packed_prefix_matches_full" \
        "$donor/sparse_mla/test_sparse_mla.py::test_sparse_mla_rotated_chunked" \
        "$pkg/test_migration_device.py" "${traces[@]}" \
        -k "(4x4 and flash and (not test_moe_block_accuracy or checkpoint)) or (galaxy4x4 and (spilled_decay or raw_output or mismatched_state_width))"
}

# Only overlap the two disjoint meshes. On a fresh Galaxy let the first launcher
# discover the binding while the device is idle before opening the other half.
topo=models/demos/common/prefill/runners/topology_configuration
if [[ -f "$topo/pipeline_prefill_request_intragalaxy_2rank_4x4.$(hostname).yaml" ]]; then
    run_half top 0 & top=$!
    run_half bottom 1 & bottom=$!
    rc=0
    wait "$top" || rc=1
    wait "$bottom" || rc=1
    exit "$rc"
fi
run_half top 0
run_half bottom 1
