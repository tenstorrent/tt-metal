#!/bin/bash
# K-E profiling window v2 (D-767 follow-up; v1 = ke_prof_window.sh is frozen): per-op device profile of the drafter round (trace A's programs) at B = 4 / 8 / 16 lanes (R = 8 / 4 / 2 rows per lane, K = R - 1), ONE tp rank per CHIP, no ARs, no merge:
# every lane count runs on its OWN single chip, the three in PARALLEL (distinct chips; v1's PAR pattern).  The caller holds the claim (queue_keprof2_v1.sh does):
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_prof2 60 1 2 3 && bin/chips.sh run ke_prof2 -- bash <this file> [label]; bin/chips.sh release ke_prof2
# Per lane count L (chip c_L): ablate (subset + micro traces, no profiler, 20 min cap) -> prof (device profiler, ONE eager round: per-program kernel_ns / cores / name, 15 min) -> traceprof (+ TT_METAL_TRACE_PROFILER: real in-trace gaps, may fail, 15 min).
#   ~35 min wall (the three chips in parallel).  Reads: the sum of kernel_ns per class vs B (SDPA, R2, dyn_conv, ring, shuffle, matmuls must be flat; sdpa grows only if the per-(lane, group) core split saturates), traced round vs sum = dispatch gaps.
# env: LANES="4 8 16" (one chip each, in CHIPS order), STEPS="ablate prof traceprof", KE_BUILT_TREE.  json/jsonl: g0/ke_prof_<label>_L<lanes>_*; reports + logs in $OUT.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/draft
L=${1:-keprof2_$(date -u +%m%d_%H%MZ)}; G0=/home/ttuser/ssinghal/qwen4_program/g0
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window v2 STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_prof2 -- bash $0)"; exit 2; }
CACHE=${TT_METAL_CACHE:-/home/ttuser/ssinghal/qwen4_program/cache/ke_prof}
MGD1=/home/ttuser/ssinghal/main/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
IFS=, read -ra CHIPS <<< "$TT_VISIBLE_DEVICES"; read -ra LN <<< "${LANES:-4 8 16}"; STEPS=${STEPS:-"ablate prof traceprof"}
[ ${#CHIPS[@]} -ge ${#LN[@]} ] || { echo "K-E window v2 STOP: ${#LN[@]} lane counts need ${#LN[@]} chips, claim has ${#CHIPS[@]} ($TT_VISIBLE_DEVICES)"; exit 2; }
echo "K-E window v2 $L: chips=$TT_VISIBLE_DEVICES lanes='${LN[*]}' steps='$STEPS' load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
PROF="TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1"
run() {  # run <chip> <lanes> <step> <timeout s> <extra env...> -- args...
  local c=$1 b=$2 n=$3 to=$4; shift 4; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env TT_VISIBLE_DEVICES=$c TT_MESH_GRAPH_DESC_PATH=$MGD1 TT_METAL_CACHE=$CACHE/${n}_L$b "${envs[@]}" timeout -s TERM "$to" taskset -c 0-3 "$PY" $T/draft_prof_v2.py --label "${L}_L$b" --lanes $b "$@" > "$OUT/${n}_L$b.log" 2>&1
  echo "step $n lanes $b (chip $c) exit $?"; grep -E "SUMMARY|FATAL|Error|Traceback|FAILED|MISMATCH|subset" "$OUT/${n}_L$b.log" | cut -c1-240 | tail -n 8
}
for i in "${!LN[@]}"; do
  ( b=${LN[$i]}; c=${CHIPS[$i]}
    for s in $STEPS; do case $s in
      ablate) run $c $b ablate 1200 -- --mode ablate;;
      prof) run $c $b prof 900 $PROF -- --mode prof;;
      traceprof) run $c $b traceprof 900 $PROF TT_METAL_TRACE_PROFILER=1 -- --mode traceprof;;
    esac; done ) &
done
wait
for b in "${LN[@]}"; do for f in ablate.json prof.jsonl traceprof.jsonl; do
  src=$G0/ke_prof_${L}_L${b}_${f}
  [ -f "$src" ] && "$PY" $T/draft_prof_v2.py --report "$src" > "$OUT/report_${f%%.*}_L$b.txt" 2>&1 && { echo "== L$b $f"; head -n 40 "$OUT/report_${f%%.*}_L$b.txt"; }
done; done
exit 0
