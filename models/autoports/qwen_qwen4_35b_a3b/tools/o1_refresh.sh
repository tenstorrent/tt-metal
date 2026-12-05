#!/bin/bash
# Outcome-1 refresh: traced 40-layer + head decode at B = 1 / 8 / 16 / 32 x ctx 4096 / 32000 at the current HEAD
# (release defaults: IDDEAL on, MIN_CORES 64 for 8 <= B <= 16, AR slicing on), then the REPORT table: ms/step, tok/s,
# real-union floor (tools/roofline.py) and util. ~45 min of board. Run it under devjob from the repo root:
#   SNAPSHOT=1 HANG_S=900 bash models/autoports/qwen_qwen4_35b_a3b/tools/devjob.sh o1_final 3600 \
#     bash models/autoports/qwen_qwen4_35b_a3b/tools/o1_refresh.sh <out_dir>
# B > 1 rows use --distinct (B random positions of prefill_S4096, seed 0: the experts read are those rows' real union);
# B = 1 is the plain row. QSA caches filled with random keys to the position (--fill). One run per cell.
# Union per layer (distinct experts in prefill_S4096's moe.topk_ids at --distinct's rows, mean over the 40 layers):
# B 1: 8, B 8: 44.95, B 16: 70.30, B 32: 102.42. The floor at the 32000 rows is taken at 32768 (as in REPORT).
set -u
OUT=${1:-/tmp/o1_refresh}
mkdir -p "$OUT"
cd "$(dirname "$0")/../../../.." || exit 1  # repo root (python -m needs it)
MD=models/autoports/qwen_qwen4_35b_a3b
M=models.autoports.qwen_qwen4_35b_a3b.tests
S="python -m $M.test_decode_stack --layers 0-39 --steps 1 --tiny --head --trace --max-ctx 32768 --fill --time-iters 20"
declare -A U=([1]=8 [8]=44.95 [16]=70.30 [32]=102.42)
echo "o1_refresh HEAD $(git rev-parse --short HEAD) $(date -u +%FT%TZ)" | tee "$OUT/summary.txt"
rc=0
for b in 1 8 16 32; do
  d=""; [ "$b" -gt 1 ] && d="--distinct"
  for c in 4096 32000; do
    echo "RUN O1_D${b}_${c}"
    [ -n "${O1_TABLE_ONLY:-}" ] && continue  # re-make the table from existing logs in $OUT (no device)
    $S $d --B "$b" --time-pos "$c" > "$OUT/d${b}_${c}.log" 2>&1 || { echo "  rc=$? (see $OUT/d${b}_${c}.log)"; rc=1; }
    grep -E "traced .* us/step|^PASS|^FAIL|QSA cores" "$OUT/d${b}_${c}.log" | sort -u | head -n 4
  done
done
echo
echo "| B  | ctx   | ms/step | tok/s | real-union floor (ms) | util |" | tee -a "$OUT/summary.txt"
echo "|----|-------|---------|-------|-----------------------|------|" | tee -a "$OUT/summary.txt"
for b in 1 8 16 32; do
  for c in 4096 32000; do
    us=$(grep -soE "traced [0-9.]+ us/step" "$OUT/d${b}_${c}.log" | tail -n 1 | grep -oE "[0-9.]+")
    if [ -z "$us" ]; then
      echo "| $b | $c | FAILED | | | |" | tee -a "$OUT/summary.txt"
      continue
    fi
    fc=$c; [ "$c" = 32000 ] && fc=32768
    ms=$(python3 -c "print(f'{$us/1000:.3f}')")
    line=$(python3 "$MD/tools/roofline.py" --batch "$b" --ctx "$fc" --union "${U[$b]}" --step-ms "$ms")
    fl=$(echo "$line" | grep -oE "floor [0-9.]+" | grep -oE "[0-9.]+")
    ut=$(echo "$line" | grep -oE "util [0-9.]+" | grep -oE "[0-9.]+")
    tps=$(python3 -c "print(round($b*1e6/$us))")
    echo "| $b | $c | $ms | $tps | $fl | $ut |" | tee -a "$OUT/summary.txt"
  done
done
exit $rc
