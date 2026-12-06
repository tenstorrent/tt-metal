#!/bin/bash
# b2-gdn step 0: QWEN4_GDN_ABLATE zone sweep of the V2 two-call chain at B (default 4), replay-only (trace replay, warm-up, profiler off, watcher OFF, steady median + min).  Existing bits only, no new kernel.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> A|B|C|D|E [B]
# Each batch is one process: R0 and RN (stock) before, RN2 after the ablated units (drift check); results are GARBAGE (timing only).  zone us per layer (both gdn_step calls) = mean(RN, RN2) - RA<bit>.
#   A: 224 front-end compute, 512 gated norm, 30720 whole recurrence, 20 state IO, 1027 conv input reads, 31456 all compute zones
#   B: 32 conv+silu, 64 l2, 128 gates, 2048 / 4096 / 8192 / 16384 recurrence parts
#   C: 1 taps, 2 slots, 4 state read, 8 newest-slot write, 16 state write, 256 a/b/z reads, 1024 projection reads
#   D: floor split: 31456 | 31476 = +20 state IO | 31484 = +8 | 32483 = +1027 conv input reads | 32767 every bit;  E: 32503 = 31456|1027|20, 32759 = +256
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/ablate}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
B=${2:-4}
case ${1:-A} in
  A) U=RA224,RA512,RA30720,RA20,RA1027,RA31456;;
  B) U=RA32,RA64,RA128,RA2048,RA4096,RA8192,RA16384;;
  C) U=RA1,RA2,RA4,RA8,RA16,RA256,RA1024;;
  D) U=RA31456,RA31476,RA31484,RA32483,RA32767;;
  E) U=RA31456,RA32503,RA32759,RA32767;;
  *) echo "usage: $0 A|B|C|D|E [B]"; exit 1;;
esac
env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM ${TMO:-420} "$PY" $T/wp1_bench.py --label ablate_$1_b$B --rows $B --only R0,RN,$U,RN2 --secs ${SECS:-4} 2>&1 | tee "$OUT/ablate_$1_b$B.log" | grep -E '"unit"|wp1_summary|Error|error|Timeout|TIMEOUT'
