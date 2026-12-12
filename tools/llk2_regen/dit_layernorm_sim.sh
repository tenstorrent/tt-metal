#!/usr/bin/env bash
# Usage: tools/llk2_regen/dit_layernorm_sim.sh <stock|ivan> <bh|bh_x4> <case> [extra compare.py args]
# One compare.py kernel run of tools/llk2_regen/compare/cases/dit_layernorm.py:<case> on ttsim with this worktree's build,
# composite tolerance (pcc 0.9999, max_rel 0.02, nonfinite 0); writes <evidence>/sim/<case>.<compiler>[.<tag>].{json,log}.
# bh_x4 opens a 2x2 mesh with FABRIC_1D and fast dispatch. Set TAG=... to suffix the outputs, FOLD=1 for the
# compiler's fold dump (own cache; then tools/llk2_regen/fold_check.sh on it). KDIR=<dir> runs from <dir> as the cwd, so a
# candidate kernel at <dir>/tt_metal/tt-llk/llk2/kernels/ shadows the tree's (relative kernel paths resolve against
# the cwd first), with its own JIT cache (cache tag suffix -kdir).
set -u
c=$1 cfg=$2 case=$3; shift 3
here=$(cd "$(dirname "$0")/../.." && pwd)
source "$here/tools/llk2_regen/wt_env.sh"
eval "$(tools/llk2_regen/compiler_env.sh "$c" --cache-tag k-dit_layernorm-sim${KDIR:+-kdir} ${FOLD:+--fold-dump})"
wt=$PWD
[[ -n ${KDIR:-} ]] && cd "$KDIR"
E="$REGEN_DATA/wan22_t2v_qb2-20261211-2106/evidence/k:dit_fused_distributed_rmsnorm_dit_layernorm_fused_compute_d740420d/sim"
mkdir -p "$E"
name=$case.$c${TAG:+.$TAG}
extra=()
if [[ $cfg == bh_x4 ]]; then extra=(--mesh 2x2 --fabric FABRIC_1D); export TTSIM_FAST_DISPATCH=1; fi
start=$(date +%s)
timeout "${SIM_TIMEOUT:-3000}" "$wt/tools/llk2_regen/ttsim_env.sh" "$cfg" -- python "$wt/tools/llk2_regen/compare/compare.py" kernel \
    --case "$wt/tools/llk2_regen/compare/cases/dit_layernorm.py:$case" --out "$E/$name.json" \
    --tol '{"pcc":0.9999,"max_rel":0.02,"nonfinite":0}' "${extra[@]}" "$@" > "$E/$name.log" 2>&1
rc=$?
echo "rc=$rc wall_s=$(( $(date +%s) - start )) log=$E/$name.log"
grep -E "LLK2_SWITCH|^$case|Error|error:" "$E/$name.log" | sort | uniq -c | head -20
exit $rc
