#!/usr/bin/env bash
# Usage: regen board run --run <run dir> --item <item> --timeout <s> -- tools/llk2_regen/dit_layernorm_board.sh <outdir> [cases...]
# One board pass for dit_layernorm (P150, TP 1 at the traced per-device shape): per compiler (stock, ivan) compare.py
# kernel (1.0 vs 2.0, saved outputs) then timing.py kernel (A/B interleaved, 5 repeats) for each case
# (default tp1_f32aff_16384 tp1_bf16aff_16384 tp1_f32out_16384). Uses this worktree's build; outputs under <outdir>.
set -u
out=$1; shift
cases=("$@"); [[ ${#cases[@]} -gt 0 ]] || cases=(tp1_f32aff_16384 tp1_bf16aff_16384 tp1_f32out_16384)
here=$(cd "$(dirname "$0")/../.." && pwd)
source "$here/tools/llk2_regen/wt_env.sh"
mkdir -p "$out"
tol='{"pcc":0.9999,"max_rel":0.02,"nonfinite":0}'
for c in stock ivan; do
    (
        eval "$(tools/llk2_regen/compiler_env.sh "$c" --cache-tag k-dit_layernorm-board)"
        for k in "${cases[@]}"; do
            s=$(date +%s)
            python tools/llk2_regen/compare/compare.py kernel --case "tools/llk2_regen/compare/cases/dit_layernorm.py:$k" \
                --out "$out/cmp_$k.$c.json" --tol "$tol" --save "$out/save_$c" > "$out/cmp_$k.$c.log" 2>&1
            echo "compare $k $c rc=$? wall_s=$(( $(date +%s) - s ))"
            grep -E "LLK2_SWITCH|out0|PASS|FAIL" "$out/cmp_$k.$c.log" | sort | uniq -c
        done
        s=$(date +%s)
        python tools/llk2_regen/timing/timing.py kernel $(printf -- "--case tools/llk2_regen/compare/cases/dit_layernorm.py:%s " "${cases[@]}") \
            --out-dir "$out/timing_$c" --repeats 5 --iters 3 --warmup 2 > "$out/timing_$c.log" 2>&1
        echo "timing $c rc=$? wall_s=$(( $(date +%s) - s ))"
        grep -iE "median|diff" "$out/timing_$c.log" | tail -8
    )
done
