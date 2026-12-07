#!/bin/bash
# QMK_MCAST_SAFE check (decode-hang fix candidate, kernels/mk/qmk_common.hpp mcast_write_safe): (1) bitwise equality
# of the safe multicast vs the plain one (test_mk_layer L2 / L3, B 1 / 8, row 0 and intermediates, 4 steps, as A's
# uni_smoke), (2) traced 40 layers + head cost, flag off vs on, B 1 / 8 / 32 at ctx 4096 (o1_refresh settings), B 8
# twice in opposite order (noise). Run from the repo root under devjob:
#   SNAPSHOT=1 bash models/autoports/qwen_qwen4_35b_a3b/tools/devjob.sh msafe_check 2700 \
#     bash models/autoports/qwen_qwen4_35b_a3b/tools/mcast_safe_check.sh <out_dir> [smoke|cost|all]
set -u
OUT=${1:-/tmp/msafe_check}; WHAT=${2:-all}
mkdir -p "$OUT"
cd "$(dirname "$0")/../../../.." || exit 1
M=models.autoports.qwen_qwen4_35b_a3b.tests
rc=0
if [ "$WHAT" != cost ]; then
  O=$OUT/row0_plain.pt; rm -f "$O"
  echo "RUN smoke plain $(date -u +%T)"
  env -u QMK_MCAST_SAFE timeout 600 python -m $M.test_mk_layer --layer 2 3 --B 1 8 --steps 4 --tiny --stages0 --row0-out "$O" \
    > "$OUT/smoke_plain.log" 2>&1 || rc=1
  grep -E "PASS|FAIL|bitwise|Error|Traceback" "$OUT/smoke_plain.log" | cut -c1-220 | tail -8
  echo "RUN smoke safe $(date -u +%T)"
  QMK_MCAST_SAFE=1 timeout 600 python -m $M.test_mk_layer --layer 2 3 --B 1 8 --steps 4 --tiny --stages0 --row0-ref "$O" \
    > "$OUT/smoke_safe.log" 2>&1 || rc=1
  grep -E "PASS|FAIL|bitwise|Error|Traceback" "$OUT/smoke_safe.log" | cut -c1-220 | tail -12
fi
if [ "$WHAT" != smoke ]; then
  S="python -m $M.test_decode_stack --layers 0-39 --steps 1 --tiny --head --trace --max-ctx 32768 --fill --time-iters 20 --time-pos 4096"
  cell() {  # flag B
    local d=""; [ "$2" -gt 1 ] && d="--distinct"
    local f="$OUT/cost_s$1_b$2_$(date +%s).log"
    QMK_MCAST_SAFE=$1 timeout 900 $S $d --B "$2" > "$f" 2>&1 || { echo "  rc=$? $f"; rc=1; }
    echo "COST safe=$1 B=$2: $(grep -oE "traced [0-9.]+ us/step" "$f" | tail -n 1) $(date -u +%T)"
  }
  for b in ${COST_B:-1 8 32}; do cell 0 "$b"; cell 1 "$b"; done
  [ -z "${COST_B:-}" ] && { cell 1 8; cell 0 8; }
fi
exit $rc
