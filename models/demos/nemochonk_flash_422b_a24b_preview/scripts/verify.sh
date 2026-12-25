#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# Serial device qualification. The shared launcher selects this Galaxy's physical tray map.
set -euo pipefail
: "${M5_CHECKPOINT:?Set the path to the Flash checkpoint}"
: "${TT_D_GEN_HOME:?Set the path to tt-d-gen}"
: "${1:?Provide a new output directory}"
mkdir -- "$1"
results="$(realpath "$1")"
export M5_CHECKPOINT="$(realpath "$M5_CHECKPOINT")"
export TT_D_GEN_HOME="$(realpath "$TT_D_GEN_HOME")"
cd "$(dirname "$0")/../../../.."
export TT_METAL_HOME="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
pkg=models/demos/nemochonk_flash_422b_a24b_preview
donor=models/demos/deepseek_v3_d_p/tests
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD > "$results/commit"
    git status --porcelain > "$results/tree"
else
    # The CI worker may receive an unpacked artifact without a Git directory.
    echo "${GITHUB_SHA:?Provide the build revision for an unpacked checkout}" > "$results/commit"
    echo "Unpacked artifact, Git status unavailable" > "$results/tree"
fi
run_suite() {
    local name=$1
    shift
    echo "Running $name"
    "$@" -sxq --junitxml="$results/$name.xml" 2>&1 | tee "$results/$name.log"
    python - "$results/$name.xml" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
if not cases or any(case.find(tag) is not None for case in cases for tag in ("skipped", "error", "failure")):
    raise SystemExit("The qualification suite requires all selected tests to pass")
print(f"Verified {len(cases)} cases in {sys.argv[1]}")
PY
}
run_suite host python -m pytest "$pkg/tests/host" "$pkg/tests/bringup" "$donor/moe_block/test_moe_block_ffn_packing.py" "$donor/test_kv_chunk_table.py"
TT_VISIBLE_DEVICES=0 run_suite local python -m pytest "$pkg/tests/ops"
TT_VISIBLE_DEVICES=0 run_suite sparse-vk python -m pytest \
    tests/ttnn/unit_tests/operations/sdpa/test_sparse_sdpa.py -k "scaled_fp8_vk or scaled_fp8_kv"
for half in top bottom; do
    export M5_RANK=0
    if [[ $half == bottom ]]; then export M5_RANK=1; fi
    run_suite "$half-conv" bash "$donor/run_4x4_stage_tests.sh" --half "$half" -- \
        "$donor/kda/components/test_qkv_convolution_exchange.py" -k "4x4 and flash"
    run_suite "$half-recurrence" bash "$donor/run_4x4_stage_tests.sh" --half "$half" -- \
        tests/ttnn/integration_tests/kda/test_summarize_chunk_recurrence_mesh.py \
        "$donor/kda/components/test_relay_chunk_scan.py" -k "galaxy4x4 and (spilled_decay or summary_state_storage or raw_output or mismatched_state_width)"
    run_suite "$half-blocks" bash "$donor/run_4x4_stage_tests.sh" --half "$half" -- \
        "$pkg/tests/blocks"/test_*.py "$pkg/tests/perf/test_projection_plans.py::test_flash_projection_plans" -k 4x4
done
