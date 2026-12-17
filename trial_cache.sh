#!/bin/bash
# TRIAL ONLY: JIT cache reuse after one BH header edit (shard 1/3).
B=./build/test/tt_metal/unit_tests_llk
run() { local t=$SECONDS; $B >/tmp/pass_$1.log 2>&1; local rc=$?; echo "PASS $1 rc=$rc s=$((SECONDS-t)) $(grep -a -E '^\[  PASSED  \]|FAILED TEST' /tmp/pass_$1.log | head -2 | tr '\n' ' ')"; }
edit() { echo "// trial edit $1" >> "$2"; }
run cold
run warm
edit 1 tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h; run sfpu_exp
edit 2 tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_binary.h; run eltwise_binary
edit 3 tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_pack.h; run llk_pack
edit 4 tt_metal/tt-llk/tt_llk_blackhole/common/inc/ckernel.h; run ckernel
du -sh ~/.cache/tt-metal-cache
