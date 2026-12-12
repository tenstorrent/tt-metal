#!/usr/bin/env bash
# Usage: tools/llk2_regen/llk2_host_tests.sh [COMPILERS_DIR]
# Compiles the LLK 2.0 host-only tests (tt_metal/tt-llk/llk2/tests/host/*.cpp, all static_asserts) with host g++,
# clang++ (if found) and the device compilers under COMPILERS_DIR (default $REGEN_DATA/$REGEN_RUN_ID/compilers:
# sfpi-8.5.0 = stock, ivan-0b10-rebuild/sfpi = Ivan) with the JIT's language flags, in both Dest modes.
# Exit status: 0 when every compile passes.
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
llk2=$here/tt_metal/tt-llk/llk2
cdir=${1:-${REGEN_DATA:-/localdev/$USER/llk2-regen-data}/${REGEN_RUN_ID:-wan22_t2v_qb2-20261211-2106}/compilers}
fails=0
run() {
    local name=$1
    shift
    if "$@" > /tmp/llk2_host_test.$$ 2>&1; then echo "PASS $name"; else echo "FAIL $name"; sed -n 1,20p /tmp/llk2_host_test.$$; fails=$((fails + 1)); fi
    rm -f /tmp/llk2_host_test.$$
}
for t in "$llk2"/tests/host/*.cpp; do
    tn=$(basename "$t" .cpp)
    for fp32 in 0 1; do
        inc=(-I"$llk2/inc/common" -I"$llk2/inc/blackhole" -DLLK2_DEST_FP32=$fp32)
        run "$tn g++ fp32=$fp32" g++ -std=c++20 -Wall -Wextra -Werror "${inc[@]}" -fsyntax-only "$t"
        for cl in clang++-20 clang++; do
            if command -v $cl > /dev/null; then
                run "$tn $cl fp32=$fp32" $cl -std=c++20 -Wall -Wextra -Werror "${inc[@]}" -fsyntax-only "$t"
                break
            fi
        done
        for dc in sfpi-8.5.0/compiler ivan-0b10-rebuild/sfpi/compiler; do
            gxx=$cdir/$dc/bin/riscv-tt-elf-g++
            [ -x "$gxx" ] || { echo "SKIP $tn $dc (not found)"; continue; }
            run "$tn $dc fp32=$fp32" "$gxx" -mcpu=tt-bh-tensix -std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -Wall -Werror \
                "${inc[@]}" -fsyntax-only "$t"
        done
    done
done
echo "host tests: $fails failure(s)"
[ $fails -eq 0 ]
