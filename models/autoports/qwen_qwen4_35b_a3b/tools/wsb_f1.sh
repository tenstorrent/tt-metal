#!/bin/bash
# Workstream B fast test F1: traced decode step (40 layers + head) of the SERVED bucket stacks at long context.
# Each bucket stack is built with the flags the 8-seat generator uses for it (tt/generator.py bucket build):
#   B1 / B2: QMK_GR_XL=1 (plain, below QWEN4_BUCKET_INVARIANT_MIN 4); B4: QMK_GR_XL=1 QMK_XP_IDDEAL=1.
# Pool = the release pool 563200 tokens (--num-blocks 4400 device blocks), so qsa_cores_for sees the served tokens
# in flight; B1 uses --max-ctx 524288 (served max_pos -> 59 QSA cores at every context, as served).
# CELLS="B:ctx ..." (default the ladder); EXTRA_ENV="K=V ..." applied to every cell (candidate switches).
# Run from the repo root under devjob: SNAPSHOT=1 DEVJOB_REPO=<wt> HANG_S=1200 bash .../tools/devjob.sh NAME 7200 \
#   bash models/autoports/qwen_qwen4_35b_a3b/tools/wsb_f1.sh <out_dir>
set -u
OUT=${1:-/tmp/wsb_f1}; mkdir -p "$OUT"
cd "$(dirname "$0")/../../../.." || exit 1
M=models.autoports.qwen_qwen4_35b_a3b.tests
CELLS=${CELLS:-"1:32000 1:131000 1:262000 1:520000 2:32000 2:131000 2:262000 4:32000 4:131000"}
ITERS=${ITERS:-20}
echo "wsb_f1 $(date -u +%FT%TZ) cells: $CELLS extra: ${EXTRA_ENV:-}" | tee -a "$OUT/summary.txt"
rc=0
for c in $CELLS; do
  b=${c%%:*}; p=${c##*:}
  case $b in
    1) env="QMK_GR_XL=1"; mc=524288; d="";;
    2) env="QMK_GR_XL=1"; mc=262144; d="--distinct";;
    4) env="QMK_GR_XL=1 QMK_XP_IDDEAL=1"; mc=131072; d="--distinct";;
    *) env="QMK_GR_XL=1"; mc=$(( 563200 / b / 1024 * 1024 )); d="--distinct";;
  esac
  [ "$p" -ge "$mc" ] && mc=$(( (p / 1024 + 1) * 1024 ))
  log="$OUT/b${b}_${p}.log"
  echo "RUN B=$b pos=$p max_ctx=$mc env: $env ${EXTRA_ENV:-}"
  t0=$(date +%s)
  env $env ${EXTRA_ENV:-} python -m $M.test_decode_stack --layers 0-39 --steps 1 --tiny --head --trace \
    --max-ctx $mc --num-blocks 4400 --fill --time-pos $p --time-iters $ITERS --B $b $d > "$log" 2>&1 || { echo "  rc=$?"; rc=1; }
  us=$(grep -soE "traced [0-9.]+ us/step" "$log" | tail -n 1 | grep -oE "[0-9.]+")
  qc=$(grep -m1 -soE "[0-9]+ QSA cores" "$log")
  echo "| $b | $p | ${us:-FAILED} | $qc | $(( $(date +%s) - t0 )) s |" | tee -a "$OUT/summary.txt"
done
exit $rc
