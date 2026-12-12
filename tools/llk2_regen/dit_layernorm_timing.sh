#!/usr/bin/env bash
# Usage: regen board run --run <run dir> --item <item> --timeout <s> -- <wt>/prof/tools/llk2_regen/dit_layernorm_timing.sh <outdir> [cases...]
# Timing only (timing.py kernel, A/B interleaved, 5 repeats x 3 iters) of tools/llk2_regen/compare/cases/dit_layernorm.py
# cases (default the three TP-1 16384 forms), Ivan first then stock, with this worktree's build.
# Run it through the in-tree symlink <wt>/prof (-> .): with the worktree's own absolute path the device profiler's
# 16-bit zone hashes of two firmware zones collide (NCRISC-FW vs SUBORDINATE-ACTIVE-ERISC1-FW) and ReadDeviceProfiler
# throws; the prof/ prefix gives distinct hashes. Moves the stale profiler zone logs aside first.
# KDIRS="name=dir ..." times candidate kernels too: each runs with <dir> as the cwd (its
# tt_metal/tt-llk/llk2/kernels/dit_layernorm_fused.cpp shadows the tree's) and its own JIT cache; outputs
# timing_<name>_<compiler>. The tree's kernel is name 'tree'.
set -u
out=$1; shift
cases=("$@"); [[ ${#cases[@]} -gt 0 ]] || cases=(tp1_f32aff_16384 tp1_bf16aff_16384 tp1_f32out_16384)
here=$(cd "$(dirname "$0")/../.." && pwd)
source "$here/tools/llk2_regen/wt_env.sh"
mkdir -p "$out"
logs=$here/generated/profiler/.logs
if [[ -d $logs ]]; then mkdir -p "$out/stale_profiler_logs"; mv "$logs"/*zone_src_locations.log "$out/stale_profiler_logs/" 2>/dev/null; fi
for c in ${COMPILERS:-ivan stock}; do
    for kd in tree=. ${KDIRS:-}; do
        name=${kd%%=*} dir=${kd#*=}
        (
            eval "$(tools/llk2_regen/compiler_env.sh "$c" --cache-tag k-dit_layernorm-board-$name)"
            cd "$dir"
            s=$(date +%s)
            python "$here/tools/llk2_regen/timing/timing.py" kernel \
                $(printf -- "--case $here/tools/llk2_regen/compare/cases/dit_layernorm.py:%s " "${cases[@]}") \
                --out-dir "$out/timing_${name}_$c" --repeats ${REPEATS:-5} --iters 3 --warmup 2 > "$out/timing_${name}_$c.log" 2>&1
            echo "timing $name $c rc=$? wall_s=$(( $(date +%s) - s ))"
            grep -iE "median|diff" "$out/timing_${name}_$c.log" | tail -8
        )
    done
done
