#!/bin/bash
# K-E profiling window: where do the 4.41 ms of the traced G-E2 round go?  ONE chip (any free one), ~35 min sequential (3 chips + PAR=1: ~15 min), SIGTERM only, op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_prof 45 1 && bin/chips.sh run ke_prof -- bash <this file> [label]; bin/chips.sh release ke_prof
#   (3 chips at once:  bin/chips.sh acquire ke_prof 45 1 2 3 && bin/chips.sh run ke_prof -- env PAR=1 bash <this file> [label])
# Steps (every step's full log is $OUT/<step>.log; a failing step is reported and the window goes on; the three steps are independent):
#   1 ablate     draft_prof.py --mode ablate     subset traces (whole round / D5 / D6 at 1, 2, 3, 5 layers / selector), micro traces of every op class at its real shape (us per program IN A TRACE),
#                                                custom ops at 8 / 16 / 32 / 64 cores; no profiler.  json: g0/ke_prof_<label>_ablate.json            (cap 20 min)
#   2 prof       draft_prof.py --mode prof       TT_METAL_DEVICE_PROFILER=1 (+ MID_RUN_DUMP, CPP_POST_PROCESS): ONE eager round, a profiler read after every segment: per-program kernel_ns / cores / name.
#                                                jsonl: g0/ke_prof_<label>_prof.jsonl                                                                  (cap 15 min)
#   3 traceprof  draft_prof.py --mode traceprof  as prof + TT_METAL_TRACE_PROFILER=1: ONE traced replay, per-program start / end inside the trace = the real gaps (profiler + trace support is WIP: may fail; reported). (cap 15 min)
#   4 report     draft_prof.py --report <file>   the tables (host only) into $OUT/report_*.txt and echoed
# Python-only on the merged build (the p0 tree env, as ke_ge1_window_v2.sh); cores 0-3 (timing).  Load check: the traced numbers are device-timed, but start only with load1 < 4.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/draft
L=${1:-ke_prof_$(date -u +%m%d_%H%MZ)}
G0=/home/ttuser/ssinghal/qwen4_program/g0
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_prof -- bash $0)"; exit 2; }
CLAIM=$TT_VISIBLE_DEVICES; CACHE=${TT_METAL_CACHE:-/home/ttuser/ssinghal/qwen4_program/cache/ke_prof}
MGD1=/home/ttuser/ssinghal/main/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
IFS=, read -ra CHIPS <<< "$CLAIM"
echo "K-E window prof $L: claim=$CLAIM par=${PAR:-0} load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
PROF="TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1"
run() {  # run <chip> <step> <timeout s> <extra env...> -- args...   (the chip's own mask + the p150 1x1 descriptor + its own JIT cache)
  local c=$1 n=$2 to=$3; shift 3; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env TT_VISIBLE_DEVICES=$c TT_MESH_GRAPH_DESC_PATH=$MGD1 TT_METAL_CACHE=$CACHE/$n "${envs[@]}" timeout -s TERM "$to" taskset -c 0-3 "$PY" $T/draft_prof.py --label "$L" "$@" > "$OUT/$n.log" 2>&1
  echo "step $n (chip $c) exit $?"; grep -E "SUMMARY|FATAL|Error|Traceback|FAILED|MISMATCH|subset" "$OUT/$n.log" | cut -c1-240 | tail -n 12
}
if [ "${PAR:-0}" = 1 ] && [ ${#CHIPS[@]} -ge 3 ]; then
  run ${CHIPS[0]} ablate 1200 -- --mode ablate &
  run ${CHIPS[1]} prof 900 $PROF -- --mode prof &
  run ${CHIPS[2]} traceprof 900 $PROF TT_METAL_TRACE_PROFILER=1 -- --mode traceprof &
  wait
else
  c=${CHIPS[0]}
  run $c ablate 1200 -- --mode ablate
  run $c prof 900 $PROF -- --mode prof
  run $c traceprof 900 $PROF TT_METAL_TRACE_PROFILER=1 -- --mode traceprof
fi
for f in ablate.json prof.jsonl traceprof.jsonl; do
  src=$G0/ke_prof_${L}_${f}
  [ -f "$src" ] && "$PY" $T/draft_prof.py --report "$src" > "$OUT/report_${f%%.*}.txt" 2>&1 && { echo "== $f"; head -n 60 "$OUT/report_${f%%.*}.txt"; }
done
/home/ttuser/ssinghal/qwen4_program/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "$OUT/report_ablate.txt" "bash ke_prof_window.sh $L" 2>/dev/null
exit 0
