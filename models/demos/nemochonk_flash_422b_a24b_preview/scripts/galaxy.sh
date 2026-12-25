#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# Use the same per-host physical mapping as the donor 4x4 launcher.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export TT_METAL_HOME="$PWD" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
donor=models/demos/deepseek_v3_d_p
topo=models/demos/common/prefill/runners/topology_configuration
binding="$topo/pipeline_prefill_request_intragalaxy_2rank_4x4.$(hostname).yaml"
if [[ ! -f "$binding" ]]; then
    python3 "$donor/utils/gen_pipeline_binding.py" --layout 4x4
fi
if [[ $# -eq 0 ]]; then
    echo "Supply a two-rank command to run under tt-run" >&2
    exit 2
fi
export PREFILL_MANIFEST="$PWD/$donor/tt/runners/manifests/mistral_5_flash_4x4.json"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/flash.yaml"; rmdir "$tmp"' EXIT
python3 - "$binding" "$tmp/flash.yaml" <<'PY'
import json
import os
import sys
from pathlib import Path
import yaml

spec = yaml.safe_load(Path(sys.argv[1]).read_text())
env = spec["global_env"]
env.update(json.loads(Path(os.environ["PREFILL_MANIFEST"]).read_text())["env"])
env["PREFILL_MANIFEST"] = os.environ["PREFILL_MANIFEST"]
if int(env["PREFILL_NUM_USERS"]) != 16:
    raise ValueError("The Flash Galaxy manifest must allocate exactly 16 users")
budget = os.environ.get("PREFILL_FORWARD_TOKENS_BUDGET", "2560")
if budget not in ("2560", "10240"):
    raise ValueError("Expected F1 or F4")
env["PREFILL_FORWARD_TOKENS_BUDGET"] = budget
# tt-run passes only the binding's global environment to both stages.
for name in (
    "M5_CHECKPOINT", "M5_GOLDEN", "M5_EAGER_TIMING_RUNS", "M5_LONG_TIMING", "M5_PROBE_F1",
    "M5_FP32_RESIDUAL", "M5_REAL_REPLAY", "M5_STORED_REPLAY", "M5_REPLAY_TAIL_CHUNKS", "M5_REPLAY_ALL_POSITIONS", "M5_REFERENCE_TOP1",
    "M5_HELD_OUT_REPLAY", "M5_HELD_OUT_STORED_REPLAY",
    "M5_TIMED_TRACE", "M5_CAPTURE_BOUNDARY", "M5_STAGE_PROFILE", "M5_MOE_CALIBRATION",
    "M5_MOE_CONVERSION", "M5_MOE_UP_RESIDUAL", "PREFILL_FLASH_ROUTED_CONVERSION",
    "M5_RESIDENT_TIMING", "M5_BLOCK_INPUTS", "M5_MOE_EXTRA_REPLAYS", "MOE_PERF_BARRIER", "M5_CAPTURE_MOE_ROUTES",
    "MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_",
    "NUMBA_THREADING_LAYER", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "PREFILL_HF_MODEL", "PREFILL_TTNN_CACHE", "PREFILL_H2D_SERVICE_ID", "PREFILL_USE_TRACE",
    "PREFILL_TRACE_REGION_SIZE", "PREFILL_MODEL_DESCRIPTOR_PATH", "PREFILL_MIGRATION_TABLE_PATH",
    "PREFILL_MIGRATION_DEVICE_MAP_PATH", "PREFILL_MIGRATION_EXPORT_TO_FILE",
    "PREFILL_LAYER_COMPLETION_RING", "TT_D_GEN_HOME", "TT_METAL_FABRIC_DISABLE_INTERMESH_VC",
):
    if name in os.environ:
        env[name] = os.environ[name]
Path(sys.argv[2]).write_text(yaml.safe_dump(spec, sort_keys=False))
PY
tt-run --rank-binding "$tmp/flash.yaml" --mpi-args "--bind-to none" -- "$@"
