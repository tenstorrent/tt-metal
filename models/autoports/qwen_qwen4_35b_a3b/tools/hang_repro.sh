#!/bin/bash
# Decode-hang repro for the served gpqa_cut8_172k stop (B=8, 3 active rows, ~102.4K, page-table reloads): a 9.5M
# all-reduce iteration soak (2^23 lead) first, then the vLLM-block crossing cases (test_decode_stack --cross-pos), then fixed-position traced timing at long context.
# A hang dump per case: Metal's operation timeout (OP_TIMEOUT_S) serializes Inspector and runs tt-triage on it (see
# triage_big.py); a stall monitor with live triage is the backup (STALL_S, under devjob's HANG_S; see run_case).
# Run from the repo root under devjob:
#   PRIO=1 SNAPSHOT=1 HANG_S=1800 bash models/autoports/qwen_qwen4_35b_a3b/tools/devjob.sh hang_repro 6000 \
#     bash models/autoports/qwen_qwen4_35b_a3b/tools/hang_repro.sh <out_dir> [start_by_utc]
set -u
OUT=${1:-/tmp/hang_repro}
START_BY=${2:-}
STALL_S=${STALL_S:-600}  # backup only: the operation timeout (OP_TIMEOUT_S) catches a hang first
OP_TIMEOUT_S=${OP_TIMEOUT_S:-120}
mkdir -p "$OUT"
cd "$(dirname "$0")/../../../.." || exit 1
if [ -n "$START_BY" ] && [ "$(date +%s)" -gt "$(date -u -d "$START_BY" +%s)" ]; then
  echo "GATE: past $START_BY, not run"
  exit 0
fi
M=models.autoports.qwen_qwen4_35b_a3b.tests
BASE="python -m $M.test_decode_stack --layers 0-39 --steps 1 --tiny --head --trace --max-ctx 172032 --fill"
# the served gpqa_cut8 KV pool (674 vLLM blocks = 5392 device blocks): B x max-ctx blocks does not fit DRAM at B 8
# (slots 0-3 get blocks at max-ctx 172032: the active rows)
NB="--num-blocks 5392"
CROSS="$BASE $NB --time-pos 102124 --cross-pos 101764,102088,102124 --cross-steps 800"
CROSS131="$BASE $NB --time-pos 131000 --cross-pos 130900,130950,131000 --cross-steps 300"
CASES=${CASES:-"STEP_AR CROSS_B8 CROSS_B3 FIXED LONG_B8"}
want() { case " $CASES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
FIXED="$BASE --time-iters 200 --distinct"

TB="python3 /home/ubuntu/bringup/tt-metal/models/autoports/qwen_qwen4_35b_a3b/tools/triage_big.py"
triage() {  # name tag: live tt-triage (raised Cap'n Proto limit, see triage_big.py) -> $OUT/<name>_<tag>.*
  local f="$OUT/${1}_$2"
  timeout 120 $TB --probe 2>&1 | grep "^\[probe\]"
  timeout 240 $TB --disable-progress --disable-colors --llm-output-path="$f.csv" --triage-summary-path="${f}_summary.txt" \
    > "$f.txt" 2>&1
  echo "[triage] $1 $2: rc=$? ($(wc -l < "$f.txt") lines, $(grep -c ": pass" "$f.txt") pass, $(grep -c ": FAIL" "$f.txt") FAIL) -> $f.*"
  grep -E ": FAIL" "$f.txt" | head -n 5
}

# a case's output goes to the job log (devjob's hang watchdog sees it) and a file. The stall monitor arms at the
# case's first [cross] / [soak] line (not during build / fill). EARLY_AT (a log pattern, default "step 2000:"): one
# live triage on the healthy run, so the dump path is known to work. On a stall (no output for STALL_S): triage, wait
# STALL_S, triage again (same waits = a hang, not slowness), then kill the case: rc 99, no further cases run
run_case() {
  local name=$1
  shift
  local log="$OUT/$name.log"
  echo "RUN $name $(date -u +%H:%M:%SZ)"
  : > "$log"
  # the hang dump that works (see triage_big.py): Metal's operation timeout serializes Inspector, then runs triage on
  # the serialized replies while the hung process is alive; the process then raises and the case ends (rc 99 below)
  local tl="$OUT/${name}_logs" tf="$OUT/${name}_timeout"
  rm -rf "$tl"; mkdir -p "$tl"
  TT_METAL_LOGS_PATH="$tl" TT_METAL_OPERATION_TIMEOUT_SECONDS=$OP_TIMEOUT_S TT_METAL_INSPECTOR_SERIALIZE_ON_DISPATCH_TIMEOUT=1 \
  TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE="timeout 600 $TB --inspector-log-path=$tl/generated/inspector --inspector-rpc-port=1 --disable-progress --disable-colors --llm-output-path=$tf.csv --triage-summary-path=${tf}_summary.txt > $tf.txt 2>&1" \
  "$@" > >(tee "$log") 2>&1 &
  local pid=$! armed=0 early=0 hung=0
  while kill -0 $pid 2>/dev/null; do
    sleep 10
    [ $armed = 0 ] && grep -qE "^\[(cross|soak)\]" "$log" && armed=1
    if [ $early = 0 ] && [ -n "${EARLY_AT:-}" ] && grep -q -- "$EARLY_AT" "$log"; then
      early=1
      triage "$name" early
    fi
    local age=$(( $(date +%s) - $(stat -c %Y "$log") ))
    if [ $armed = 1 ] && [ $age -ge "$STALL_S" ]; then
      hung=1
      echo "[stall] $name: no output for ${age} s ($(date -u +%H:%M:%SZ)), last line: $(tail -n 1 "$log" | cut -c1-160)"
      triage "$name" stall1
      sleep "$STALL_S"
      triage "$name" stall2
      echo "[stall] $name: killing the case (pid $pid) $(date -u +%H:%M:%SZ)"
      kill $pid; sleep 5; kill -9 $pid 2>/dev/null
      break
    fi
  done
  wait $pid
  local rc=$?
  [ $hung = 1 ] && rc=99
  if [ -e "$tf.txt" ]; then
    echo "[timeout] $name: Metal operation timeout -> triage on serialized Inspector: $(wc -l < "$tf.txt") lines, $(grep -c ": pass" "$tf.txt") pass, $(grep -c ": FAIL" "$tf.txt") FAIL -> $tf.*"
    grep -E ": FAIL" "$tf.txt" | head -n 5
    rc=99
  fi
  echo "rc=$rc ($name) $(date -u +%H:%M:%SZ)"
  [ $rc = 99 ] && { echo "hang_repro: HANG in $name, stopping (boards need a reset)"; exit 99; }
  return $rc
}

# all-reduce iteration count, not position: the served stop came at ~82 all-reduces/step x 102.3K steps = 2^23. One
# fabric all-reduce program (test_mk_far, B 8 tiny) STEP_AR_N (default 9.5M) times back to back, progress + result /
# GEN check every 0.5M; ~2-5 min
STEP_AR_N=${STEP_AR_N:-9500000}
c8=0; c3=0
want STEP_AR && run_case STEP_AR python -m $M.test_mk_far --bs 8 --tiny --soak "$STEP_AR_N" --soak-every 500000 --soak-per-trace 500 --trace-mb 64
want CROSS_B8 && { run_case CROSS_B8 $CROSS --B 8; c8=$?; }
want CROSS131_B8 && run_case CROSS131_B8 $CROSS131 --B 8
want CROSS_B3 && { run_case CROSS_B3 $CROSS --B 3; c3=$?; }
if want FIXED; then  # every row active: B 3 only (B 8 x 100K+ positions exceeds the DRAM pool)
  run_case HANG_B3_100000 $FIXED --B 3 --time-pos 100000
fi
# step count, not position: one trace, B=8 with 3 active rows from 4096, LONG_STEPS replays without a reset, page-table
# reloads every 1024 steps as served. hang_repro2 hung after step 45000 (pos ~49.1K). Cap: positions < max-ctx 172032
# (row 2 starts at 4300: 167700 steps). Every case is gated to end by LONG_END_BY at its estimate.
LONG_STEPS=${LONG_STEPS:-167000}
LONG_END_BY=${LONG_END_BY:-2026-12-06 09:00}
fits() { [ $(( $(date +%s) + $2 )) -le "$(date -u -d "$LONG_END_BY" +%s)" ] || { echo "$1: skipped (would not end by $LONG_END_BY)"; return 1; }; }
LONG="$BASE $NB --time-pos 4300 --cross-pos 4096,4200,4300 --cross-every 1000"
want LONG_B8 && fits LONG_B8 2700 && run_case LONG_B8 $LONG --cross-steps "$LONG_STEPS" --B 8
# discriminators: position (start just below the hang position: hangs again at ~49.1K = position, else step count /
# accumulated), page-table reloads (full table loaded once), batch (B 16 programs, same 3 rows)
want POS49_B8 && fits POS49_B8 600 && run_case POS49_B8 $BASE $NB --time-pos 48300 --cross-pos 48096,48200,48300 \
  --cross-every 250 --cross-steps 4000 --B 8
want PRELOAD_B8 && fits PRELOAD_B8 2700 && run_case PRELOAD_B8 $LONG --cross-preload --cross-steps "$LONG_STEPS" --B 8
want LONG_B16 && fits LONG_B16 3000 && run_case LONG_B16 $LONG --cross-steps "$LONG_STEPS" --B 16
# LOOP_B8: LONG_B8 again and again (rows restart at 4096 each run) until a hang (run_case exits 99 with the timeout
# dump) or LOOP_END_BY (default 08:30Z 12-06). The hang is intermittent (hang_repro2 after step 45000; hang_repro3
# clean past it): the clean steps total is the rate estimate. Each run fits before LOOP_END_BY at MS_PER_STEP (13.5)
# plus LOOP_SETUP_S (360) or is shortened; no run below 10000 steps. LOOP_ARGS: extra case args (e.g. --cross-preload)
if want LOOP_B8; then
  LOOP_END_BY=${LOOP_END_BY:-2026-12-06 08:30}
  tot=0; n=0
  while true; do
    left=$(( $(date -u -d "$LOOP_END_BY" +%s) - $(date +%s) - ${LOOP_SETUP_S:-360} ))
    steps=$(( left * 1000 / ${MS_PER_STEP:-14} )); [ $steps -gt "$LONG_STEPS" ] && steps=$LONG_STEPS
    [ $steps -lt 10000 ] && break
    n=$((n + 1))
    run_case LOOP_B8_$n $LONG --cross-steps "$steps" --B 8 ${LOOP_ARGS:-} || { echo "[loop] run $n rc != 0: stopping"; break; }
    tot=$((tot + steps))
    echo "[loop] run $n clean: $steps steps; clean total $tot steps (B 8, 3 active rows) $(date -u +%H:%M:%SZ)"
  done
  echo "[loop] end: $n runs, clean total $tot steps, no hang"
fi
echo "hang_repro done"
