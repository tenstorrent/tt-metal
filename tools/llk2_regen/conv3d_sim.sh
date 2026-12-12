#!/usr/bin/env bash
# Usage: tools/llk2_regen/conv3d_sim.sh <stock|ivan> <case> [extra compare.py args]
# One compare.py kernel run of tools/llk2_regen/compare/cases/conv3d.py:<case> on ttsim (bh) with this worktree's build,
# matmul-class tolerance (pcc 0.99999, max_rel 0.01, nonfinite 0); writes <evidence>/sim/<case>.<compiler>[.<tag>].{json,log}.
# Set TAG=... to suffix the outputs, FOLD=1 for the compiler's fold dump (own cache; then fold_check.sh on it).
set -u
c=$1 case=$2; shift 2
here=$(cd "$(dirname "$0")/../.." && pwd)
source "$here/tools/llk2_regen/wt_env.sh"
eval "$(tools/llk2_regen/compiler_env.sh "$c" --cache-tag k-conv3d-sim ${FOLD:+--fold-dump})"
E="$REGEN_DATA/wan22_t2v_qb2-20261211-2106/evidence/k:conv3d_compute_4d5c31d9/sim"
mkdir -p "$E"
name=$case.$c${TAG:+.$TAG}
start=$(date +%s)
timeout "${SIM_TIMEOUT:-3000}" tools/llk2_regen/ttsim_env.sh bh -- python tools/llk2_regen/compare/compare.py kernel \
    --case "tools/llk2_regen/compare/cases/conv3d.py:$case" --out "$E/$name.json" \
    --tol '{"pcc":0.99999,"max_rel":0.01,"nonfinite":0}' "$@" > "$E/$name.log" 2>&1
rc=$?
echo "rc=$rc wall_s=$(( $(date +%s) - start )) log=$E/$name.log"
grep -E "LLK2_SWITCH|^$case|Error|error:" "$E/$name.log" | sort | uniq -c | head -20
exit $rc
