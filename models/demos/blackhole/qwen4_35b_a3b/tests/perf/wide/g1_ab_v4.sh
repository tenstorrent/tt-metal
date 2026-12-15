#!/bin/bash
# G1 thread / spin A/B (K-H, D-728): ONE cell per variant, FEEDS=off, GDN=chunk, REAL text, widths 8 and 4, one chip claim.  NOT RUN by the builder; the coordinator schedules it.  4 chips (acquire kh-g1ab ... 0 1 2 3), load1 <= 4.
#   bash g1_ab_v4.sh                                   cells: base pt read0 both omp1 async0 base   (~3 min each with a warm JIT cache: build + reference + 2 widths x 2 runs of ~95 rounds)
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_h4 VARS="base pt read0 both omp1 async0 base" bash $TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g1_ab_v4.sh
# Variants (VARS, in run order; a name twice = a drift check: base first and last).  Each cell = g1_run_v4.py with the v4 window's env (W=8 B=4, widths 4,8, QWEN4_WIDE_FEED=off, taskset 0-3, 120 s hang guard) + the variant's env:
#   base    nothing
#   pt      TT_MESH_PASS_THROUGH_THREAD_POOL=1        no dispatch / reader pool workers: the 4 per-device uploads / reads run in the caller (no fan-out + join, no 250 us post-fan-out spin of 4 pinned workers)
#   read0   QWEN4_V2_READ0=8                          the verdict row of device 0 only, the 4-device identity check on rounds 0..2, every 8th and at the end (the production setting; needs the D-728 mtp_wide.py)
#   both    pt + read0
#   omp1    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1      torch / BLAS intra-op pools (4 threads by default under taskset 0-3)
#   async0  QWEN4_V2_ASYNC_READ=0                     the verdict read is a blocking read (cv wait) instead of record_event + event_synchronize (a pure spin)
#   all     both + omp1
#   tapl1   QWEN4_PLE_TAP_L1=1                        NOT a thread knob: the PLE tap product in L1 instead of DRAM (D-310 measured -95 us per 2 PLE calls at k = 1; placement only; the wide path honours it since D-728). Device lever: run it last
#   nosp    TT_METAL_OPERATION_TIMEOUT_SECONDS=0      NEGATIVE CONTROL (expected worse): the completion reader loses its sched_yield() and hard-spins (the served worker runs with 5.0 = the yield loop, like the 120 here: parity, so 0 is NOT the production setting)
# env: TREE, BUILT, PY, PROMPTS_FILE / PLEN (the v4 window's: real text, the first 4 TI prompts of 64 ids), NEW (96: must equal the reference's n), REF (the reference ids: default dfl_kh/g1/feed_chunk_ref_v4.json of the v4 window; if it is missing the first cell
#   writes ab_ref_v4.json and the others are gated against that one), TIME_CPUS=0-3 (the CPU rule), LOAD_MAX=4.5, RERUN=1, QUIET_WAIT=600, KH_CACHE, FORCE=1, XENV (extra env of EVERY cell, after the variant's), WIDTHS=8,4.
# Gates: STRICT = the same-width repeat ids and the ids == the reference at both widths (no knob may change a token).  The table: g1_run_v4.py --ab-compare (loop wall of both runs, mean, d vs the first cell, host_ms = loop - replay, the verdict wait, the host
#   phases before it, 1 ms grid fraction, run-queue delay of all our threads and of the pinned pool workers, involuntary switches, load1).  The loop wall of one cell is noisy (+-1 ms, tick-aligned): trust a variant only when it beats BOTH base cells.
# exit: 0 | 3 preflight / no claim | 4 a strict gate failed | 5 timing contaminated after the rerun | 124 timeout | other = the cell's rc.  A failing cell STOPS the sequence.  Do not edit while it runs (fixes go in g1_ab_v5.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h4}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g1ab; VARS=${VARS:-base pt read0 both omp1 async0 base}; NEW=${NEW:-96}; WIDTHS=${WIDTHS:-8,4}
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-4.5}; RERUN=${RERUN:-1}; QUIET_WAIT=${QUIET_WAIT:-600}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=$P/dfl_kh/g1; mkdir -p "$OUT"; STAMP=$(date -u +%m%d_%H%MZ); LOG=$OUT/ab_v4_$STAMP.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
venv() { case $1 in
  base) echo "";;
  pt) echo "TT_MESH_PASS_THROUGH_THREAD_POOL=1";;
  read0) echo "QWEN4_V2_READ0=8";;
  both) echo "TT_MESH_PASS_THROUGH_THREAD_POOL=1 QWEN4_V2_READ0=8";;
  omp1) echo "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1";;
  async0) echo "QWEN4_V2_ASYNC_READ=0";;
  all) echo "TT_MESH_PASS_THROUGH_THREAD_POOL=1 QWEN4_V2_READ0=8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1";;
  tapl1) echo "QWEN4_PLE_TAP_L1=1";;
  nosp) echo "TT_METAL_OPERATION_TIMEOUT_SECONDS=0";;
  *) return 1;;
esac; }
for v in $VARS; do venv $v > /dev/null || { say "unknown variant '$v' (base pt read0 both omp1 async0 all tapl1 nosp)"; exit 3; }; done
PF=${PROMPTS_FILE-$P/g0/ti_prompts_v1.json}
if [ "$PF" = random ] || { [ -z "${PROMPTS_FILE:-}" ] && [ ! -s "$PF" ]; }; then PF=""; PLEN=${PLEN:-16}; else PLEN=${PLEN:-64}; fi
PROMPTS="--users 4 --prompt-len $PLEN --seed 0 --context 8192"; [ -n "$PF" ] && PROMPTS="$PROMPTS --prompts-file $PF"
if [ -n "$PF" ]; then
  [ -s "$PF" ] || { say "PREFLIGHT: PROMPTS_FILE $PF missing"; exit 3; }
  $PY -c "import json,sys;p=json.load(open('$PF'))[:4];sys.exit(0 if len(p)==4 and all(isinstance(x,list) and len(x)>=$PLEN for x in p) else 1)" || { say "PREFLIGHT: the first 4 prompts of $PF are not token-id lists of >= $PLEN ids"; exit 3; }
fi
G=$T/tests/perf/wide/g1_run_v4.py
for f in $G $T/ttnn/wide_feed.py $T/ttnn/wide_feed_dev.py; do [ -f "$TREE/$f" ] || { say "PREFLIGHT: $TREE/$f missing (wrong TREE?)"; exit 3; }; done
grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && grep -q "QWEN4_GDN_CHUNK_REAL" "$TREE/$T/ttnn/dfl/chunk_plan.py" || { say "PREFLIGHT: $TREE has no K-A chunk wiring / real kernel"; exit 3; }
grep -q "def ab_compare" "$TREE/$G" || { say "PREFLIGHT: $TREE has no g1_run_v4.py --ab-compare (the D-728 commit)"; exit 3; }
case " $VARS " in *" read0 "*|*" both "*|*" all "*) grep -q "read0_cadence" "$TREE/$T/ttnn/mtp_wide.py" || { say "PREFLIGHT: VARS has a READ0 variant but $TREE/$T/ttnn/mtp_wide.py has no READ0 support (the D-728 commit)"; exit 3; };; esac
# the chunk contract env (the v4 window's); anything already exported wins
export QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1}
export QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
REF=${REF:-$OUT/feed_chunk_ref_v4.json}; WRITE_REF=0; [ -s "$REF" ] || { REF=$OUT/ab_ref_v4.json; WRITE_REF=1; say "no reference ids: the first cell writes $REF"; }
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }   # over <a> <b>: a > b
L1=$(load1); say "G1 A/B: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT vars='$VARS' widths=$WIDTHS prompts=${PF:-random} plen=$PLEN cpus=$TIME_CPUS ref=$REF load1=$L1"
if over $L1 4 && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK 120 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0
run_once() { # run_once <label> <timeout_s> <envs...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/${lab}_v4.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/${lab}_v4.log" | grep -E '^\{"ev": "(built|reference|info|expected|slope|verdict|feed_ref|feed_gate|strict)"|prefill|Error|error|Traceback|tokens' | cut -c1-420 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  MAXL=$(awk 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$lf"); say "cell $lab rc=$RC max load1 $MAXL ($(wc -l < "$lf") samples)"
}
cell() { # cell <label> <timeout_s> <jsonl> <envs...> -- <python args...>: run_once + the load guard (a contaminated cell that PASSED is rerun once, when the box is quiet)
  local lab=$1 to=$2 jl=$3; shift 3; local first=0 rerun=0 pre; pre=$(load1)
  rm -f "$jl"; run_once "$lab" "$to" "$@"; local rc=$RC; first=$MAXL
  if [ $rc -eq 0 ] && over $MAXL $LOAD_MAX && [ "$RERUN" = 1 ]; then
    say "cell $lab CONTAMINATED (max load1 $MAXL > $LOAD_MAX): rerun once after load1 <= 4 (up to ${QUIET_WAIT}s)"
    mv "$jl" "${jl%.jsonl}_try1.jsonl"; local t0=$(date +%s)
    while over $(load1) 4 && [ $(( $(date +%s) - t0 )) -lt $QUIET_WAIT ]; do sleep 20; done
    rerun=1; rm -f "$jl"; run_once "$lab" "$to" "$@"; rc=$RC
  fi
  local c=false; over $MAXL $LOAD_MAX && c=true
  echo "{\"ev\": \"contamination\", \"cell\": \"$lab\", \"max_load1\": $MAXL, \"pre_load1\": $pre, \"first_max_load1\": $first, \"limit\": $LOAD_MAX, \"contaminated\": $c, \"rerun\": $([ $rerun = 1 ] && echo true || echo false), \"samples\": $(wc -l < "$OUT/${lab}_v4.load")}" | tee -a "$jl" | tee -a "$LOG"
  return $rc
}
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk QWEN4_WIDE_FEED=off"
FILES=(); declare -A SEEN
for v in $VARS; do
  n=$(( ${SEEN[$v]:-0} + 1 )); SEEN[$v]=$n; lab=$v; [ $n -gt 1 ] && lab=$v$n
  JL=$OUT/ab_${STAMP}_${lab}_v4.jsonl
  if [ $WRITE_REF = 1 ]; then GATE="--tokens-out $REF"; WRITE_REF=0; else GATE="--tokens-ref $REF"; fi
  cell ab_${STAMP}_$lab 1500 "$JL" $W $(venv $v) -- $G $PROMPTS --new-tokens $NEW --widths $WIDTHS --repeat 1 --no-mixed --no-pin $GATE --load-max $LOAD_MAX --out "$JL"
  rc=$?; [ $rc -eq 0 ] || { say "STOP: variant $lab rc=$rc ($([ $rc -eq 4 ] && echo 'a STRICT gate failed: a knob changed the ids, or the same-width repeat differs' || echo 'cell failed'))"; exit $rc; }
  FILES+=("$lab=$JL")
done
say "A/B table (d = the cell's mean loop wall minus the first cell's; trust a variant only when it beats both base cells):"; $PY $TREE/$G --ab-compare "${FILES[@]}" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
