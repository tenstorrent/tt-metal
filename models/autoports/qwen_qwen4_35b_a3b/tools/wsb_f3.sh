#!/bin/bash
# Workstream B F3: decode hang soak of the served bucket stacks at long context (run_case from hang_repro.sh: Metal
# operation timeout -> Inspector + triage dump; stall monitor backup). Cases: CASES="NAME ..." from the table below;
# each NAME = "env|B|cross-pos|steps". Run from the repo root under devjob (HANG_S > STALL_S):
#   SNAPSHOT=1 HANG_S=1800 bash .../tools/devjob.sh wsb_f3 7200 bash models/autoports/qwen_qwen4_35b_a3b/tools/wsb_f3.sh <out>
set -u
OUT=${1:-/tmp/wsb_f3}
STALL_S=${STALL_S:-600}
OP_TIMEOUT_S=${OP_TIMEOUT_S:-120}
mkdir -p "$OUT"
cd "$(dirname "$0")/../../../.." || exit 1
M=models.autoports.qwen_qwen4_35b_a3b.tests
TB="python3 /home/ubuntu/bringup/tt-metal/models/autoports/qwen_qwen4_35b_a3b/tools/triage_big.py"
triage() {
  local f="$OUT/${1}_$2"
  timeout 120 $TB --probe 2>&1 | grep "^\[probe\]"
  timeout 240 $TB --disable-progress --disable-colors --llm-output-path="$f.csv" --triage-summary-path="${f}_summary.txt" \
    > "$f.txt" 2>&1
  echo "[triage] $1 $2: rc=$? ($(wc -l < "$f.txt") lines) -> $f.*"
}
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


# served bucket flags: B4 = QMK_GR_XL=1 QMK_XP_IDDEAL=1; B2 = QMK_GR_XL=1. Pool 563200 tokens = 4400 device blocks.
B4E="QMK_GR_XL=1 QMK_XP_IDDEAL=1"
STEPS=${STEPS:-5000}
declare -A C=(
  [B4_23]="$B4E|4|100000,60000,120000,30000"
  [B4_64]="$B4E QMK_QSA_MIN_CORES=64|4|100000,60000,120000,30000"
  [B4_64_4K]="$B4E QMK_QSA_MIN_CORES=64|4|4000,3000,4096,2000"
  [B4_64_R3]="$B4E QMK_QSA_MIN_CORES=64|4|100000,60000,120000"
  [B2_64]="QMK_GR_XL=1 QMK_QSA_MIN_CORES=64|2|200000,120000"
  [B2_23]="QMK_GR_XL=1|2|200000,120000"
)
for name in ${CASES:-B4_23 B4_64}; do
  IFS='|' read -r e b cp <<< "${C[$name]}"
  mx=0; for p in ${cp//,/ }; do [ "$p" -gt "$mx" ] && mx=$p; done
  mc=$(( (mx + STEPS) / 1024 * 1024 + 2048 ))
  run_case "$name" env $e ${EXTRA_ENV:-} python -m $M.test_decode_stack --layers 0-39 --steps 1 --tiny --head --trace \
    --max-ctx $mc --num-blocks 4400 --fill --time-pos $mx --cross-pos "$cp" --cross-steps "$STEPS" --cross-every 250 --B $b
done
echo "wsb_f3 done"
