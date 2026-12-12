#!/usr/bin/env bash
# Usage: source tools/llk2_regen/wt_env.sh [--cache-tag TAG]   # run this built worktree's ttnn with the base python env
# Puts this worktree's ttnn (its own _ttnn.so and libs) ahead of the base's editable install on sys.path, makes the
# worktree the runtime root and the cwd, and gives it its own JIT cache (TT_METAL_CACHE=/localdev/$USER/cache/tt-metal-TAG).
_wt=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
_tag=wt-$(basename "$_wt")
[[ "${1:-}" == --cache-tag ]] && _tag=$2
source /localdev/pmilenkovic/cache_env.sh
export CCACHE_BASEDIR=/localdev/pmilenkovic/llk2-regen-work CCACHE_NOHASHDIR=1 REGEN_DATA=/localdev/pmilenkovic/llk2-regen-data
source /localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106/base/python_env/bin/activate
export PYTHONPATH=$_wt/ttnn:$_wt:$_wt/tools
export TT_METAL_RUNTIME_ROOT=$_wt TT_METAL_HOME=$_wt
export TT_METAL_CACHE=/localdev/$USER/cache/tt-metal-$_tag
cd "$_wt"
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106 REGEN_RUN=wan22_t2v_qb2-20261211-2106
