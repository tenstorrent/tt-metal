#!/usr/bin/env bash
# Usage: tools/llk2_regen/dit_rmsnorm_simperf.sh <ivan|stock> <case> [repeats]
# ttsim-perf (bh_x4_perf, 2x2 mesh, FABRIC_1D, fast dispatch) A/B cycle estimate of a ring case of
# compare/cases/dit_rmsnorm.py via ttsim_case_cycles.py; writes <evidence>/simperf/<case>.<compiler>.{json,log,report.csv}.
set -u
c=$1 case=$2 rep=${3:-5}
here=$(cd "$(dirname "$0")/../.." && pwd)
source "$here/tools/llk2_regen/wt_env.sh"
eval "$(tools/llk2_regen/compiler_env.sh "$c" --cache-tag k-dit_rmsnorm-simperf)"
E="$REGEN_DATA/wan22_t2v_qb2-20261211-2106/evidence/k:dit_fused_distributed_rmsnorm_dit_rmsnorm_fused_compute_d4fb0e48/simperf"
mkdir -p "$E"
export TTSIM_FAST_DISPATCH=1
s=$(date +%s)
timeout "${SIM_TIMEOUT:-5400}" tools/llk2_regen/ttsim_env.sh bh_x4_perf -- python tools/llk2_regen/ttsim_case_cycles.py \
    --case "tools/llk2_regen/compare/cases/dit_rmsnorm.py:$case" --out "$E/$case.$c.json" --op-code DitFused \
    --repeats "$rep" --mesh 2x2 --fabric FABRIC_1D
echo "rc=$? wall_s=$(( $(date +%s) - s ))"
