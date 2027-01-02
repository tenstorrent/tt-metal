#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Run the 4x4-stage test rows on one BH Galaxy tray half: a single [4,4] mesh with a line on axis 0 and a
# ring on axis 1, the mesh of each 4x4 prefill stage (SP on axis 0, TP on the ring).
#
# The rows (ids containing "4x4") need the Galaxy narrowed to one tray half: TT_VISIBLE_DEVICES set to
# that half's 16 chips and TT_MESH_GRAPH_DESC_PATH naming the [LINE, RING] 4x4 descriptor, which is what
# this script sets up. Unnarrowed, the system mesh is 8x4 and those rows skip. The half -> device map is per-galaxy, so it comes from
# gen_pipeline_binding.py --layout 4x4 (generated once per host, galaxy must be idle).
#
# Usage, from TT_METAL_HOME (the repo root):
#   models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh [--half top|bottom] [-- <extra pytest args>]
#   models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh -- path/to/test_x.py -k "4x4 and foo"
#
# With no test paths after --, runs the RMSNorm and dense FFN suite below (plus any options given).
set -euo pipefail

# For a test or worker spanning both stages, pass a manifest and a complete command.
#   run_4x4_stage_tests.sh --both <manifest.json> [--env VAR,VAR] -- python3 -m pytest <test>
HALF=
MANIFEST=
PASS_ENV=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --half) HALF="$2"; shift 2 ;;
    --both) MANIFEST="${2:?expected a stage manifest}"; shift 2 ;;
    --env) PASS_ENV="${2:?expected comma-separated environment names}"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -n "$MANIFEST" ]]; then
  [[ -z "$HALF" && -f "$MANIFEST" && $# -gt 0 ]] || {
    echo "--both needs a manifest, no --half, and a command after --" >&2; exit 2;
  }
else
  [[ -z "$PASS_ENV" ]] || { echo "--env requires --both" >&2; exit 2; }
fi
HALF=${HALF:-top}
case "$HALF" in
  top) RANK=0 ;;
  bottom) RANK=1 ;;
  *) echo "--half must be top or bottom" >&2; exit 2 ;;
esac

TOPO=models/demos/common/prefill/runners/topology_configuration
BINDING="$TOPO/pipeline_prefill_request_intragalaxy_2rank_4x4.$(hostname).yaml"
if [[ ! -f "$BINDING" ]]; then
  python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4
fi

if [[ -n "$MANIFEST" ]]; then
  # tt-run applies the host binding to both workers. Overlay this model's geometry
  # and only the selected test inputs, keeping each rank's chip map intact.
  exec python3 - "$BINDING" "$MANIFEST" "$PASS_ENV" "$@" <<'PYLAUNCH'
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import yaml

binding, manifest, names, *command = sys.argv[1:]
spec = yaml.safe_load(Path(binding).read_text())
profile = json.loads(Path(manifest).read_text())["env"]
budget = profile.get("PREFILL_FORWARD_TOKENS_BUDGET", profile["PREFILL_CHUNK_SIZE"])
if os.environ.get("PREFILL_FORWARD_TOKENS_BUDGET", budget) != budget:
    sys.exit("The requested forward budget disagrees with the stage manifest")
env = spec.setdefault("global_env", {})
env.update(profile, PREFILL_MANIFEST=str(Path(manifest).resolve()), PREFILL_FORWARD_TOKENS_BUDGET=budget)
env.update({k: os.environ[k] for k in names.split(",") if k in os.environ})
with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as cfg:
    yaml.safe_dump(spec, cfg)
    cfg.flush()
    sys.exit(subprocess.call(["tt-run", "--rank-binding", cfg.name, "--mpi-args", "--bind-to none", "--", *command]))
PYLAUNCH
fi

VISIBLE=$(sed -nE "s/.*\{rank: $RANK, .*TT_VISIBLE_DEVICES: \"([0-9,]+)\".*/\1/p" "$BINDING")
if [[ -z "$VISIBLE" ]]; then
  echo "no TT_VISIBLE_DEVICES for rank $RANK in $BINDING; regenerate it" >&2
  exit 1
fi

export TT_VISIBLE_DEVICES="$VISIBLE"
export TT_MESH_GRAPH_DESC_PATH="$TOPO/single_4x4_sp1_mgd.textproto"
echo "4x4 stage, $HALF half: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"

T=models/demos/deepseek_v3_d_p/tests
# The [RING, RING] carve's rows (ROWS_SELECTOR of run_subtorus_4x4_tests.sh) request a TorusXY fabric, which this
# [LINE, RING] tray half cannot bring up, so the default suite leaves them out.
RING_RING_ROWS="torus-xy-4x4 or 4x4-torus-xy or SP4xTP4-torus-xy or torusxy-mesh-4x4 or -xy4 or xy4- or _xy4 or ring_ring_4x4 or 4x4-subtorus"
# Test paths given after -- replace the default suite; bare options (-rA, -x, ...) add to it. pytest keeps
# only the last -k, so a user's -k is pulled out and put back last: as given with test paths, and merged
# with the 4x4 filter for the default suite.
has_paths=false
user_k=""
args=()
while (($#)); do
  case "$1" in
    -k) user_k=$2 && shift ;;
    -k*) user_k=${1#-k} ;;
    *.py | *.py::*) has_paths=true && args+=("$1") ;;
    *) args+=("$1") ;;
  esac
  shift
done
set -- ${args[@]+"${args[@]}"}
if $has_paths; then
  if [[ -n "$user_k" ]]; then set -- "$@" -k "$user_k"; fi
else
  set -- "$@" \
    "$T/pcc/test_rmsnorm.py" \
    "$T/pcc/test_ffn.py::test_ffn_pcc" \
    -k "4x4 and not ($RING_RING_ROWS)${user_k:+ and ($user_k)}"
fi

# python3 -m puts the cwd (TT_METAL_HOME) on sys.path; bare pytest under --import-mode=importlib does not, and the
# root conftest.py imports from models.
exec python3 -m pytest "$@"
