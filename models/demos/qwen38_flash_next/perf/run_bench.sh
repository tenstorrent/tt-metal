#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# End-to-end benchmark of Qwen3.8-Flash-Next on a Blackhole Galaxy: the timing matrix of the full model, the same
# timing on a bounded stack, then one profiled prefill + decode step of that stack under Tracy and its analysis.
# The stack step measures the profiled stack (traced decode, as the profile) without the profiler, so the profile's
# numbers have an unprofiled reference (the full 48-layer model does not fit Tracy's host memory). Everything lands in
# one directory.
#
# Usage (from the tt-metal root, python_env active, device hygiene checked, see README.md):
#   bash models/demos/qwen38_flash_next/perf/run_bench.sh <label> [bench.py args for the timing step...]
# Env:
#   QWEN38_BENCH_STEPS        steps to run, comma-separated   (default: timing,stack,profile)
#   QWEN38_STACK_LAYERS       decoder layers of the stack and profile steps (default: 4, one GDN/attention cycle)
#   QWEN38_BENCH_OUT          output directory                (default: generated/qwen38_bench/<time>_<label>)
#   QWEN38_PROFILE_ISL        input length of the stack timing and the profiled prefill (default: 128)
#   QWEN38_PROFILE_PYTHON     1: Tracy zones for the Python calls of the profiled pass (default: 1)
#   QWEN38_PROFILE_ARGS       extra bench.py args for the profile step, e.g. "--profile-flush-layers 8"
#   QWEN38_GOLDEN             golden file (bench.py --record-golden) the timing step checks accuracy against
#   QWEN38_TRACY_OP_SUPPORT   Tracy --op-support-count       (default: 100000)
set -euo pipefail

if [[ $# -lt 1 ]]; then
    sed -n '5,21p' "$0" >&2
    exit 2
fi
label=$1
shift

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../../.." && pwd)
cd "$repo_root"

export TT_METAL_HOME="$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export TT_MESH_GRAPH_DESC_PATH="${TT_MESH_GRAPH_DESC_PATH:-$repo_root/tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto}"
export HF_MODEL="${HF_MODEL:-Qwen/Qwen3.8-Flash-Next}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# Debug features and device filters change what is measured; a benchmark runs without them.
for v in TT_METAL_SIMULATOR TT_METAL_SLOW_DISPATCH_MODE TT_METAL_WATCHER TT_METAL_DPRINT_CORES \
    TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS TT_METAL_LLK_ASSERTS TT_METAL_CLEAR_L1 TT_METAL_CLEAR_DRAM \
    TT_METAL_FORCE_JIT_COMPILE TT_METAL_RISCV_DEBUG_INFO TT_METAL_VISIBLE_DEVICES TT_VISIBLE_DEVICES \
    TT_METAL_DEVICE_PROFILER TTNN_CONFIG_OVERRIDES; do
    if [[ -n ${!v:-} ]]; then
        echo "unsetting $v=${!v} for the benchmark" >&2
        unset "$v"
    fi
done

stamp=$(date +%Y%m%d-%H%M%S)
commit=$(git rev-parse --short=10 HEAD)
out="${QWEN38_BENCH_OUT:-generated/qwen38_bench/${stamp}_$label}"
steps=",${QWEN38_BENCH_STEPS:-timing,stack,profile},"
stack_layers="${QWEN38_STACK_LAYERS:-4}"
profile_isl="${QWEN38_PROFILE_ISL:-128}"
golden=()
[[ -n ${QWEN38_GOLDEN:-} ]] && golden=(--golden "$QWEN38_GOLDEN")
python_zones=()
[[ ${QWEN38_PROFILE_PYTHON:-1} == 1 ]] && python_zones=(--python-zones)
mkdir -p "$out"
echo "output: $out"

if [[ $steps == *,timing,* ]]; then
    python3 "$script_dir/bench.py" --label "$label" --out "$out/timing" "${golden[@]}" "$@" 2>&1 | tee "$out/timing.log"
fi

if [[ $steps == *,stack,* ]]; then
    python3 "$script_dir/bench.py" --label "$label" --out "$out/stack" --n-layers "$stack_layers" --isl "$profile_isl" \
        --batch 8 2>&1 | tee "$out/stack.log"
fi

if [[ $steps == *,profile,* ]]; then
    # shellcheck disable=SC2086
    # --check-exit-code: a bench.py failure fails the step instead of being post-processed.
    python3 -m tracy -r -p -v --check-exit-code --op-support-count "${QWEN38_TRACY_OP_SUPPORT:-100000}" -o "$out/profile/tracy" \
        "$script_dir/bench.py" --profile --profile-isl "$profile_isl" --n-layers "$stack_layers" --label "$label" \
        --out "$out/profile" --skip-hygiene "${python_zones[@]}" ${QWEN38_PROFILE_ARGS:-} 2>&1 | tee "$out/profile.log"
    ops_csv=$(ls -t "$out"/profile/tracy/reports/*/ops_perf_results_*.csv | head -1)
    python3 "$script_dir/analyze_profile.py" "$out/profile" --ops-csv "$ops_csv"
    # The trace for the Tracy GUI, named after the model, the start time and the commit it ran on.
    trace="$out/profile/${HF_MODEL##*/}_${stamp}_${commit}.tracy"
    mv "$(dirname "$ops_csv")/tracy_profile_log_host.tracy" "$trace"
    echo "trace: $trace"
fi
echo "results: $out"
