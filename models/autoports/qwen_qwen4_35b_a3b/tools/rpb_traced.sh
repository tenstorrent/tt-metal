#!/bin/bash
# rpb 3 vs rpb 4 (QMK_RPB=4, QMK_MV_OUT_ALIGN=1, AR lanes (6,8);(6,9)): traced 40 layers + head, o1_refresh's flags,
# interleaved A/B. Builds the rpb 4 weight cache (variants 1 / 8) first if missing. Run under devjob from the repo root:
#   SNAPSHOT=1 bash models/autoports/qwen_qwen4_35b_a3b/tools/devjob.sh rpb4_traced 2400 \
#     bash models/autoports/qwen_qwen4_35b_a3b/tools/rpb_traced.sh <out_dir> [cells]
# cells: space-separated cfg:B:ctx (cfg rpb3 / rpb4), default the B=1 / B=8 set below. Time box RPB_TBOX s (1700).
set -u
OUT=${1:-/tmp/rpb_traced}; mkdir -p "$OUT"
CELLS=${2:-"rpb3:1:4096 rpb4:1:4096 rpb3:8:4096 rpb4:8:4096 rpb3:1:32000 rpb4:1:32000 rpb3:1:4096 rpb4:1:4096"}
cd "$(dirname "$0")/../../../.." || exit 1
M=models.autoports.qwen_qwen4_35b_a3b
C4=${RPB4_CACHE:-/home/ubuntu/bringup/cache/qwen4_weights_v1_rpb4}
S="python -m $M.tests.test_decode_stack --layers 0-39 --steps 1 --tiny --head --trace --max-ctx 32768 --fill --time-iters 20"
T0=$(date +%s)
if [ ! -f $C4/manifest.json ]; then
  echo "BUILD rpb4 cache $(date -u +%T)"
  QMK_RPB=4 QMK_MV_OUT_ALIGN=1 python -m $M.tt.weight_cache build --rpb 4 --variants 1,8 --out $C4 2>&1 \
    | grep -E "layout probe|layer_|head|built|Error|Traceback|Stale" | cut -c1-200
  [ -f $C4/manifest.json ] || { echo "NO rpb4 cache"; exit 1; }
  echo "BUILT $(( $(date +%s) - T0 )) s"
fi
T1=$(date +%s); n=0
for cell in $CELLS; do
  IFS=: read cfg b c <<< "$cell"; n=$((n + 1))
  if [ $(( $(date +%s) - T1 )) -gt ${RPB_TBOX:-1700} ]; then echo "SKIP $cell: time box"; continue; fi
  d=""; [ "$b" -gt 1 ] && d="--distinct"
  if [ $cfg = rpb4 ]; then E="QMK_RPB=4 QMK_MV_OUT_ALIGN=1"; CA="--cache $C4"; else E="QMK_RPB=3"; CA=""; fi
  log="$OUT/${n}_${cfg}_b${b}_${c}.log"
  echo "RUN $cell $(date -u +%T)"
  env $E timeout 600 $S $d --B $b --time-pos $c $CA > "$log" 2>&1 || echo "  rc=$? ($log)"
  grep -E "traced .* us/step|^PASS|^FAIL|Error|Traceback" "$log" | sort -u | head -n 4 | cut -c1-220
done
echo "DONE $(( $(date +%s) - T0 )) s"
