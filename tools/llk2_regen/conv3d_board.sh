#!/usr/bin/env bash
# Usage: regen board run --run <run dir> --item <item> --timeout <s> -- tools/llk2_regen/conv3d_board.sh <outdir> <compare|timing|both> [cases...]
# One board pass for conv3d (P150, single chip, the traced per-device shapes): per compiler (COMPILERS, default
# "stock ivan") compare.py kernel (1.0 vs 2.0, matmul-class tolerance, kernel ids traced on side A) for each case,
# then (timing|both) timing.py kernel (A/B interleaved, 5 repeats x 3 iters) over TIMING_CASES (default: the cases).
# Default cases: every v_<id> of tools/llk2_regen/compare/cases/conv3d.py. Uses this worktree's build; outputs under <outdir>.
set -u
out=$1 mode=$2; shift 2
cases=("$@")
here=$(cd "$(dirname "$0")/../.." && pwd)
source "$here/tools/llk2_regen/wt_env.sh"
if [[ ${#cases[@]} -eq 0 ]]; then
    mapfile -t cases < <(python3 -c "import re;print('\n'.join('v_'+m for m in re.findall(r'^    \(\"([0-9a-f]{8})\"', open('tools/llk2_regen/compare/cases/conv3d.py').read(), re.M)))")
fi
read -r -a tcases <<< "${TIMING_CASES:-${cases[*]}}"
mkdir -p "$out"
tol='{"pcc":0.99999,"max_rel":0.01,"nonfinite":0}'
for c in ${COMPILERS:-stock ivan}; do
    (
        eval "$(tools/llk2_regen/compiler_env.sh "$c" --cache-tag k-conv3d-board)"
        if [[ $mode == compare || $mode == both ]]; then
            for k in "${cases[@]}"; do
                s=$(date +%s)
                mkdir -p "$out/trace_$c/$k"
                python tools/llk2_regen/compare/compare.py kernel --case "tools/llk2_regen/compare/cases/conv3d.py:$k" \
                    --out "$out/cmp_$k.$c.json" --tol "$tol" --a-env "TT_LLK2_TRACE_DIR=$out/trace_$c/$k" \
                    ${CMP_EXTRA:-} > "$out/cmp_$k.$c.log" 2>&1
                echo "compare $k $c rc=$? wall_s=$(( $(date +%s) - s ))"
                grep -E "LLK2_SWITCH|out0|PASS|FAIL|ERROR" "$out/cmp_$k.$c.log" | sort | uniq -c | head -5
            done
        fi
        if [[ $mode == timing || $mode == both ]]; then
            s=$(date +%s)
            python tools/llk2_regen/timing/timing.py kernel $(printf -- "--case tools/llk2_regen/compare/cases/conv3d.py:%s " "${tcases[@]}") \
                --out-dir "$out/timing_$c" --repeats 5 --iters 3 --warmup 2 > "$out/timing_$c.log" 2>&1
            echo "timing $c rc=$? wall_s=$(( $(date +%s) - s ))"
            grep -iE "median|diff" "$out/timing_$c.log" | tail -${#tcases[@]}
        fi
    )
done
