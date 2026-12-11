#!/bin/bash
# Workstream B F2 (numerics): (a) logits dumps of the served bucket stacks for bitwise / KL comparison between builds
# (tools/wsb_cmp_logits.py): short golden (P200, dense QSA) 4 steps at B 1 / 4, and LONG: --fill random caches
# (seeded, identical across builds) + 8 steps at the long position (sparse QSA path) at B1 500K, B2 250K, B4 120K;
# (b) QSA_GATE=1: the QSA-only fp32 oracle gate in the layer configuration (test_mk_qsa --layer-cfg --lcfg-layer)
# at QSA_N cores (default 64) for B 1 / 2 / 4 at long context + the tie case. EXTRA_ENV applies to every run.
#   bash .../tools/devjob.sh wsb_f2 5400 bash models/autoports/qwen_qwen4_35b_a3b/tools/wsb_f2.sh <out_dir>
set -u
OUT=${1:-/tmp/wsb_f2}; mkdir -p "$OUT"
cd "$(dirname "$0")/../../../.." || exit 1
M=models.autoports.qwen_qwen4_35b_a3b.tests
DS="python -m $M.test_decode_stack --layers 0-39 --tiny --head --trace --num-blocks 4400 --time-iters 2"
B4E="QMK_GR_XL=1 QMK_XP_IDDEAL=1"
rc=0
run() { local n=$1; shift; echo "RUN $n $(date -u +%T)"; env "$@" > "$OUT/$n.log" 2>&1 || { echo "  rc=$? ($n)"; rc=1; }
        grep -hE "^\[long-logits\]|^PASS|^FAIL|QSA cores|-> PASS|-> FAIL" "$OUT/$n.log" | sort -u | head -n 8; }
if [ "${LOGITS:-1}" = 1 ]; then
  run s_b1 QMK_GR_XL=1 ${EXTRA_ENV:-} $DS --B 1 --steps 4 --max-ctx 524288 --save-logits $OUT/s_b1.pt
  run s_b4 $B4E ${EXTRA_ENV:-} $DS --B 4 --steps 4 --max-ctx 131072 --save-logits $OUT/s_b4.pt
  run l_b1 QMK_GR_XL=1 ${EXTRA_ENV:-} $DS --B 1 --steps 1 --max-ctx 524288 --fill --time-pos 500000 --long-logits $OUT/l_b1.pt
  run l_b2 QMK_GR_XL=1 ${EXTRA_ENV:-} $DS --B 2 --steps 1 --max-ctx 262144 --fill --time-pos 250000 --distinct --long-logits $OUT/l_b2.pt
  run l_b4 $B4E ${EXTRA_ENV:-} $DS --B 4 --steps 1 --max-ctx 131072 --fill --time-pos 120000 --distinct --long-logits $OUT/l_b4.pt
fi
if [ "${QSA_GATE:-0}" = 1 ]; then
  Q="python -m $M.test_mk_qsa --layer-cfg --lcfg-layer --lcfg-rect-idle --lcfg-n ${QSA_N:-64} --steps 4"
  run q_b1 ${EXTRA_ENV:-} $Q --B 1 --ctx 524288
  run q_b2 ${EXTRA_ENV:-} $Q --B 2 --ctx 262144
  run q_b4 ${EXTRA_ENV:-} $Q --B 4 --ctx 131072
  run q_tie ${EXTRA_ENV:-} $Q --B 4 --ctx 3000 --tie --tie-B 2 4 --tie-ctx 131072
fi
exit $rc
