#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# Usage (inside `regen board run ... --`): tools/llk2_regen/minimal_matmul_board_pass.sh OUT_ROOT [STEP ...]
#
# One board session of the minimal_matmul 2.0 port's correctness pass, so the board lock is taken once:
#   ivan   every case, Ivan 0b10 rebuild with CI flags and the rvtt_config dump (the judge), then fold_check.sh
#          over that cache                                                        -> OUT_ROOT/ivan, ivan_fold.txt
#   neg    the negative-control twin (last K block dropped) on Ivan, expected to fail -> OUT_ROOT/neg
#   negk   the K-order twin (each K block's halves swapped: ~1 ulp) on Ivan, expected to fail -> OUT_ROOT/negk
#   stock  every case with SFPI 8.5.0                                              -> OUT_ROOT/stock
#   time_ivan, time_stock   timing.py kernel, 1.0 vs 2.0 interleaved, one case per variant -> OUT_ROOT/time_<c>
# STEP defaults to: ivan neg negk stock. Each step's log is OUT_ROOT/<step>.log; the script's exit is the number
# of steps that did not end as expected.
set -uo pipefail
[[ $# -ge 1 ]] || { sed -n '6,17p' "$0" >&2; exit 2; }
out=$1; shift
steps=("$@")
[[ ${#steps[@]} -gt 0 ]] || steps=(ivan neg negk stock)
WT=$(cd "$(dirname "$0")/../.." && pwd)
run=$WT/tools/llk2_regen/minimal_matmul_run.sh
tests=$WT/tools/llk2_regen/minimal_matmul_kernel_tests.py
neg_cases=(v_b86cac23 v_42c8f4a7 v_2cdd58d6 v_6c7c5eb4 v_d9aea57f_s1)
# K order is observable only where a K block's sum rounds: HiFi4 or a 16-bit Dest (HiFi2 products are short enough
# that the fp32 sum of a K block is exact, so a swapped order gives identical bits and is harmless). K_block_tiles >= 2.
# x_3911d089_n80: the 1x8 K-loop subblock of the 2.0 kernel (16-bit Dest), full blocks.
negk_cases=(v_d9aea57f_s1 v_d9aea57f v_3911d089_s1 v_3911d089 v_50300040 x_3911d089_n80)
cases_file=$WT/tools/llk2_regen/compare/cases/minimal_matmul.py
# one case per variant, its traced shape, by device-time share
time_cases=(v_b86cac23 v_526b638a v_01a28afb v_89c3cec5 v_42c8f4a7 v_426b59aa v_50300040 v_4738aab5 v_3911d089
    v_d9aea57f v_4bc6fe9d v_f737bddb v_6c7c5eb4 v_2cdd58d6 v_4e0bdbad v_c60bfcdc v_f7fe7004)
mkdir -p "$out"
bad=0
for s in "${steps[@]}"; do
    echo "== $s $(date -u +%FT%TZ)"
    case $s in
        ivan)
            "$run" ivan-fold -- python3 "$tests" "$out/ivan" > "$out/ivan.log" 2>&1 || bad=$((bad + 1))
            # the cache dir the run used: the first line of its log
            cache=$(sed -n 's/.*TT_METAL_CACHE=\([^ ]*\).*/\1/p' "$out/ivan.log" | head -1)
            "$WT/tools/llk2_regen/fold_check.sh" "$cache" > "$out/ivan_fold.txt" 2>&1 || bad=$((bad + 1))
            ;;
        neg)
            "$run" ivan --neg -- python3 "$tests" "$out/neg" "${neg_cases[@]}" --expect-fail > "$out/neg.log" 2>&1 \
                || bad=$((bad + 1))
            ;;
        negk)
            "$run" ivan --neg-korder -- python3 "$tests" "$out/negk" "${negk_cases[@]}" --expect-fail \
                > "$out/negk.log" 2>&1 || bad=$((bad + 1))
            ;;
        stock)
            "$run" stock -- python3 "$tests" "$out/stock" > "$out/stock.log" 2>&1 || bad=$((bad + 1))
            ;;
        time_ivan | time_stock)
            comp=${s#time_}
            [[ $comp == ivan ]] || comp=stock
            case_args=()
            for v in "${time_cases[@]}"; do case_args+=(--case "$cases_file:$v"); done
            "$run" "$comp" -- python3 "$WT/tools/llk2_regen/timing/timing.py" kernel "${case_args[@]}" \
                --out-dir "$out/$s" --repeats 7 --iters 3 --warmup 2 > "$out/$s.log" 2>&1 || bad=$((bad + 1))
            ;;
        *) echo "unknown step $s" >&2; bad=$((bad + 1)) ;;
    esac
    grep -hE "^(OK|BAD)|as expected" "$out/$s.log" 2>/dev/null | cut -c1-160
    [[ $s == ivan ]] && tail -2 "$out/ivan_fold.txt"
done
echo "== done bad_steps=$bad $(date -u +%FT%TZ)"
exit "$bad"
