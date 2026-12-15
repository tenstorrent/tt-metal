#!/bin/bash
# G-A0 off-path proof, HOST ONLY (mock device, no chip): the gdn_step kernels compiled with the stub OFF (QWEN4_GDN_ROWS_STUB unset / 1) are byte-identical, in .text and .data of all
# three TRISC ELFs, to the kernels of the base ref (default ssinghal/qwen4-1m-integ), and R = 2 is NOT (the stub really is in the binary).
# (The ELF files themselves differ run to run in local-label numbers and debug comments, so the sections are compared, not the files.)
#   usage: rows_stub_offpath.sh [base-ref]        (run from anywhere; needs the python_env; ~3 min, private JIT caches under $TMPDIR)
set -eu
BASE=${1:-ssinghal/qwen4-1m-integ}
TREE=$(cd "$(dirname "$0")/../../../../../../.." && pwd)
G=models/demos/blackhole/qwen4_35b_a3b/ttnn/fused/gdn_step
T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
OC=${OC:-/home/ttuser/ssinghal/main/tt-metal/runtime/sfpi/compiler/bin/riscv-tt-elf-objcopy}
W=$(mktemp -d "${TMPDIR:-/tmp}/rows_stub_offpath.XXXX")
cd "$TREE"
export PYTHONPATH=$TREE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
trap 'rm -rf "$TREE/$G/kernels_base"' EXIT
rm -rf "$G/kernels_base" && mkdir "$G/kernels_base"
for f in reader.cpp writer.cpp compute.cpp trace.h; do git show "$BASE:$G/kernels/$f" > "$G/kernels_base/$f"; done
run() {  # cache, reps, [env...]
  c=$1; r=$2; shift 2
  env "$@" nice -n 19 taskset -c 4-7 "$PY" $T/rows_stub_mock_compile.py --rows 4 --reps "$r" --cache "$W/$c" 2>&1 | grep -E "^COMPILED|Traceback|Error" || { echo "mock compile $c failed"; exit 1; }
}
run base 1 QWEN4_GDN_KERNEL_DIR="$G/kernels_base"
run stub 1,2
sec() { for t in 0 1 2; do for s in .text .data; do "$OC" -O binary --only-section=$s "$1/trisc$t/trisc$t.elf" "$2.$t$s"; done; done; }
K1=$(ls -d "$W"/base/tt-metal-cache*/kernels/compute/*/ | head -1)
mapfile -t KS < <(ls -d "$W"/stub/tt-metal-cache*/kernels/compute/*/)
[ ${#KS[@]} = 2 ] || { echo "expected 2 stub compute variants (R=1, R=2), got ${#KS[@]}"; exit 1; }
sec "$K1" "$W/b"
n_ident=0; for K in "${KS[@]}"; do sec "$K" "$W/s"; same=1; for t in 0 1 2; do for s in .text .data; do cmp -s "$W/b.$t$s" "$W/s.$t$s" || same=0; done; done; n_ident=$((n_ident + same)); done
if [ "$n_ident" = 1 ]; then echo "OFFPATH PASS: exactly one of the two stub variants (R=1) is byte-identical to $BASE in .text/.data of trisc0-2; the other (R=2) differs"; rc=0
else echo "OFFPATH FAIL: $n_ident of 2 stub variants are identical to $BASE (want exactly 1: R=1 identical, R=2 different)"; rc=1; fi
rm -rf "$W"
exit $rc
