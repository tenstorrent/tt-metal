#!/bin/bash
# G-A0b / G-A0c off-path proof, HOST ONLY (mock device, no chip): with QWEN4_GDN_ROWS_STUB / QWEN4_GDN_ROWS_FULL / QWEN4_GDN_ROWS_CHUNKED_STUB unset the three gdn_step kernels are byte-identical, in .text and .data of EVERY RISC
# binary (reader: ncrisc; writer: brisc; compute: trisc0-2), to the kernels of the base ref (default ssinghal/qwen4-1m-integ), and the G-A0b variants (per-row, per-row + records) are NOT
# (the new code really is in the binaries).  G-A0c: the chunked stub (QWEN4_GDN_ROWS_CHUNKED_STUB=1, which needs QWEN4_GDN_OUTLINE=1) differs from the G-A0b variant 3:1 built at the same OUTLINE=1 in EVERY kernel.  OFFPATH_CORES (default 4-7) pins the compiles.  The ELF files differ run to run in local-label numbers and debug sections, so the loadable sections are compared, not the files.
#   usage: rows_full_offpath.sh [base-ref]        (run from anywhere; needs the python_env; ~2 min, private JIT caches under $TMPDIR)
set -eu
BASE=${1:-ssinghal/qwen4-1m-integ}
TREE=$(cd "$(dirname "$0")/../../../../../../.." && pwd)
G=models/demos/blackhole/qwen4_35b_a3b/ttnn/fused/gdn_step
T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
OC=${OC:-/home/ttuser/ssinghal/main/tt-metal/runtime/sfpi/compiler/bin/riscv-tt-elf-objcopy}
W=$(mktemp -d "${TMPDIR:-/tmp}/rows_full_offpath.XXXX")
cd "$TREE"
export PYTHONPATH=$TREE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
trap 'rm -rf "$TREE/$G/kernels_base"' EXIT
rm -rf "$G/kernels_base" && mkdir "$G/kernels_base"
for f in reader.cpp writer.cpp compute.cpp trace.h; do git show "$BASE:$G/kernels/$f" > "$G/kernels_base/$f"; done
run() {  # cache, variants, [env...]
  c=$1; v=$2; shift 2
  env "$@" nice -n 19 taskset -c ${OFFPATH_CORES:-4-7} "$PY" $T/rows_full_mock_compile.py --variants "$v" --cache "$W/$c" 2>&1 | grep -E "^COMPILED|Traceback|Error" || { echo "mock compile $c failed"; exit 1; }
}
run base 4:1:0:0 QWEN4_GDN_KERNEL_DIR="$G/kernels_base"
run off 4:1:0:0
run full 4:8:1:0
run rec 4:8:3:0
run rec1 4:4:3:1 QWEN4_GDN_OUTLINE=1
run chunk 4:4:0:0:1 QWEN4_GDN_OUTLINE=1
# loadable sections of every RISC binary of the kernel dir $1 (compute: trisc0-2, reader: ncrisc, writer: brisc) -> $2.<risc>.<section>
sec() {
  for r in trisc0 trisc1 trisc2 ncrisc brisc; do
    e="$1/$r/$r.elf"; [ -f "$e" ] || continue
    for s in .text .data; do "$OC" -O binary --only-section=$s "$e" "$2.$r$s"; done
  done
}
rc=0
for k in compute reader writer; do
  kb=$(ls -d "$W"/base/tt-metal-cache*/kernels/$k/*/ | head -1); ko=$(ls -d "$W"/off/tt-metal-cache*/kernels/$k/*/ | head -1)
  sec "$kb" "$W/b.$k"; sec "$ko" "$W/o.$k"
  n=0; for f in "$W"/b.$k.*; do n=$((n + 1)); cmp -s "$f" "${f/\/b./\/o.}" || { echo "OFFPATH FAIL: $k differs from $BASE in $(basename "$f")"; rc=1; }; done
  echo "$k: $n sections compared against $BASE"
  for v in full rec; do
    kv=$(ls -d "$W"/$v/tt-metal-cache*/kernels/$k/*/ | head -1); sec "$kv" "$W/$v.$k"
    d=0; for f in "$W"/b.$k.*; do cmp -s "$f" "${f/\/b./\/$v.}" || d=1; done
    # the writer's reader-side twin must differ too; a kernel a variant does not touch may stay identical (none do today: all three carry G-A0b code), so this is a hard check
    [ $d = 1 ] || { echo "OFFPATH FAIL: $k of the G-A0b variant '$v' is identical to the base (the code is not in the binary)"; rc=1; }
  done
done
for k in compute reader writer; do  # G-A0c: the chunked build differs from the same-OUTLINE G-A0b build in every kernel
  k1=$(ls -d "$W"/rec1/tt-metal-cache*/kernels/$k/*/ | head -1); kc=$(ls -d "$W"/chunk/tt-metal-cache*/kernels/$k/*/ | head -1)
  sec "$k1" "$W/r1.$k"; sec "$kc" "$W/c.$k"
  d=0; for f in "$W"/r1.$k.*; do cmp -s "$f" "${f/\/r1./\/c.}" || d=1; done
  [ $d = 1 ] || { echo "OFFPATH FAIL: $k of the G-A0c chunked build is identical to the G-A0b 3:1 build (the code is not in the binary)"; rc=1; }
done
[ $rc = 0 ] && echo "OFFPATH PASS: reader / writer / compute of the stub-off build are byte-identical to $BASE in .text/.data of every RISC; the G-A0b variants differ; the G-A0c chunked build differs from the G-A0b 3:1 build"
rm -rf "$W"
exit $rc
