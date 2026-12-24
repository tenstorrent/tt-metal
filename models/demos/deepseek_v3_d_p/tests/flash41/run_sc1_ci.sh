#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# The Blaze prefill workflow starts in the checkout. All Flash jobs are opt-in.
set -euo pipefail
export FLASH_SC1_REQUIRE_BASELINE=1
export TT_METAL_HOME="${TT_METAL_HOME:-$PWD}"
if [[ ! -f "$TT_METAL_HOME/ttnn/ttnn/distributed/ttrun.py" ]]; then
    cp -rn /ci/tt-metal/. "$TT_METAL_HOME/"
fi
cd "$TT_METAL_HOME"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TT_METAL_TRACE_ALLOC_TRACKING=1
export DSV41_HF="${DSV41_HF:-/mnt/models/blaze/deepseek-ai/DeepSeek-V4.1-Flash}"
root=/mnt/models/blaze/deepseek-ai/blaze-dsv41flash-cache/sc1/52544481
export DSV41_GOLDEN_CHUNK="${DSV41_GOLDEN_CHUNK:-$root/s56320_c5120/chunk_10}"
export SC1_CACHE="${SC1_CACHE:-$root}"
tests=models/demos/deepseek_v3_d_p/tests
run="$tests/flash41/run_sc1.sh"
out=$(mktemp -d)

case "$1" in
    components)
        g++ -Ittnn/cpp -std=c++20 -O2 -Wall -Wextra -Werror "$tests/flash41/select_pairs_host.cpp" -o "$out/select_pairs"
        "$out/select_pairs"
        # Stage tests need their own mode, prompt and results directory.
        files=(tests/ttnn/unit_tests/operations/experimental/moe_block/sparse_dispatch_2d/test_sparse_dispatch_2d.py::test_bf16_dispatch_replay)
        for file in "$tests/flash41"/test_flash41_*.py; do
            case "${file##*/}" in
                test_flash41_engram_cache.py|test_flash41_sc1.py|test_flash41_schedule.py|test_flash41_metrics.py|test_flash41_scenarios.py) ;;
                test_flash41_roles.py) files+=("$file::test_checkpoint_schedule") ;;
                test_flash41_runtime.py) files+=("$file::test_native_cache_comparison") ;;
                *) files+=("$file") ;;
            esac
        done
        export DSV41_GATE_MHC=bh_sc1
        scripts/run_safe_pytest.sh --run-all "${files[@]}" "$tests/pcc/test_mhc_mix.py" \
            "$tests/pcc/test_mhc.py::test_v41_pre_handoff" "$tests/pcc/test_mhc.py::test_v41_checkpoint_handoff" \
            "$tests/pcc/test_mhc.py::test_v41_trace_handoff" "$tests/perf/test_mhc_handoff.py" -vv \
            --junitxml="$out/components.xml"
        python3 "$tests/flash41/check_junit.py" "$out/components.xml"
        ;;
    comparison)
        export FLASH_SC1_PRECHECK=1
        unset FLASH_SC1_COMPARE
        bash "$run" timing trace "$out/trace"
        test -s "$out/trace/records.json"
        FLASH_SC1_COMPARE="$out/trace/records.json" bash "$run" timing eager "$out/eager"
        cmp "$out/trace/records.json" "$out/eager/records.json"
        ;;
    scenarios)
        bash "$run" capacity "$2" "$out/capacity"
        for workload in turns resumed limit; do
            test -s "$out/capacity/$workload-probe.json"
        done
        ;;
    probes|packed)
        bash "$run" "$1" "$2" "$out/results"
        ;;
    *) echo "Unknown Flash SC1 suite $1" >&2; exit 2 ;;
esac
