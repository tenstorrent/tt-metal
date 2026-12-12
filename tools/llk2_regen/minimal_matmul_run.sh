#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# Usage: tools/llk2_regen/minimal_matmul_run.sh <stock|ivan|ivan-fold> [--sim] [--neg | --neg-korder] -- <cmd ...>
#
# Runs <cmd> (e.g. python3 tools/llk2_regen/minimal_matmul_kernel_tests.py OUT) in this worktree's own build (its
# _ttnn.so on PYTHONPATH, the base's python_env for the rest) with the named compiler and a JIT cache of its own:
#   stock      SFPI 8.5.0                                  cache tt-metal-k-minimal_matmul-stock
#   ivan       Ivan 0b10 rebuild, CI flags (the judge)     cache from compiler_env.sh (tag k-minimal_matmul)
#   ivan-fold  the same with the rvtt_config dump (for fold_check.sh)
# --sim  ttsim (tools/llk2_regen/ttsim_env.sh bh): slow dispatch, no SFPLOADMACRO, its own cache suffix
# --neg  the negative-control twin (pass absolute paths in <cmd>): cwd is a scratch root whose tt_metal/tt-llk/llk2/kernels/minimal_matmul.cpp
#        defines LLK2_NEGATIVE_CONTROL (the last K block dropped) and includes the real kernel; kernel paths resolve
#        against the cwd first, so only that file changes. Its own cache suffix (same JIT hash as the real kernel).
# --neg-korder  the same with LLK2_NEGATIVE_CONTROL=2: each K block's second half summed before its first half (a K
#        order / L1-accumulation order bug: about 1 ulp, caught only by the bit-exact verdict). Cases with K_block >= 2.
# Env: REGEN_DATA, REGEN_RUN_ID (default wan22_t2v_qb2-20261211-2106), MM_CACHE_TAG (cache tag, default
#      k-minimal_matmul: give another worktree of this kernel its own JIT caches).
set -euo pipefail
usage() { sed -n '6,19p' "$0" >&2; exit 2; }
[[ $# -ge 2 ]] || usage
comp=$1; shift
sim=0; neg=0
while [[ $# -gt 0 && $1 != -- ]]; do
    case $1 in --sim) sim=1 ;; --neg) neg=1 ;; --neg-korder) neg=2 ;; *) usage ;; esac
    shift
done
[[ ${1:-} == -- ]] || usage
shift
WT=$(cd "$(dirname "$0")/../.." && pwd)
RUN_ID=${REGEN_RUN_ID:-wan22_t2v_qb2-20261211-2106}
REGEN_DATA=${REGEN_DATA:-/localdev/pmilenkovic/llk2-regen-data}
BASE=/localdev/pmilenkovic/llk2-regen-work/$RUN_ID/base
source /localdev/pmilenkovic/cache_env.sh
export CCACHE_BASEDIR=/localdev/pmilenkovic/llk2-regen-work CCACHE_NOHASHDIR=1 REGEN_DATA
source "$BASE/python_env/bin/activate"
export TT_METAL_HOME=$WT TT_METAL_RUNTIME_ROOT=$WT
export PYTHONPATH=$WT/ttnn:$WT:$WT/tools${PYTHONPATH:+:$PYTHONPATH}
unset TT_LLK2 TT_LLK2_KEEP_1_0 TT_METAL_CCACHE_KERNEL_SUPPORT
tag=${MM_CACHE_TAG:-k-minimal_matmul}
suffix=""
[[ $sim == 0 ]] || suffix+="-ttsim"
[[ $neg == 0 ]] || suffix+="-neg"
neg_tag=""
[[ $neg != 2 ]] || { suffix+="k"; neg_tag=_korder; }
case $comp in
    stock)
        export TT_METAL_SFPI_PATH=$REGEN_DATA/$RUN_ID/compilers/sfpi-8.5.0
        export TT_METAL_CACHE=/localdev/pmilenkovic/cache/tt-metal-$tag-stock$suffix ;;
    ivan)
        eval "$(REGEN_RUN_ID=$RUN_ID "$WT/tools/llk2_regen/compiler_env.sh" ivan --cache-tag "$tag$suffix")" ;;
    ivan-fold)
        eval "$(REGEN_RUN_ID=$RUN_ID "$WT/tools/llk2_regen/compiler_env.sh" ivan --fold-dump --cache-tag "$tag$suffix")" ;;
    *) usage ;;
esac
echo "minimal_matmul_run: compiler=$comp sim=$sim neg=$neg TT_METAL_SFPI_PATH=$TT_METAL_SFPI_PATH TT_METAL_CACHE=$TT_METAL_CACHE sha=$(git -C "$WT" rev-parse --short HEAD) dirty=$(git -C "$WT" status --porcelain | wc -l)"
cd "$WT"
if [[ $neg != 0 ]]; then
    root=$REGEN_DATA/$RUN_ID/evidence/k:minimal_matmul_compute_metal2_b86cac23/neg_root${neg_tag:-}
    mkdir -p "$root/tt_metal/tt-llk/llk2/kernels"
    printf '%s\n' '// Negative-control twin (tools/llk2_regen/minimal_matmul_run.sh --neg / --neg-korder).' \
        "#define LLK2_NEGATIVE_CONTROL $neg" "#include \"$WT/tt_metal/tt-llk/llk2/kernels/minimal_matmul.cpp\"" \
        > "$root/tt_metal/tt-llk/llk2/kernels/minimal_matmul.cpp"
    cd "$root"
fi
if [[ $sim == 1 ]]; then
    exec "$WT/tools/llk2_regen/ttsim_env.sh" bh -- "$@"
fi
exec "$@"
