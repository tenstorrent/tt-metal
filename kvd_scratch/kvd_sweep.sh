#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
cd $W
{ git submodule update --init --recursive -q && rm -rf runtime/hw && \
  env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release; } > $S/kvd_build.log 2>&1
echo "BUILD_EXIT=$?" >> $S/kvd_build.log
grep -q BUILD_EXIT=0 $S/kvd_build.log || exit 1
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W KVD_DESIGN=3 KVD_LAYERS=14,62
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
export KVD_ABLATE='[
 {"name":"full-p48-K3","planners":48,"check":true},
 {"name":"full-p24-K3","planners":24,"check":true},
 {"name":"full-p16-K3","planners":16,"check":true},
 {"name":"full-p8-K3","planners":8,"check":true},
 {"name":"full-p16-K2","planners":16,"env":{"KVD3":"K=2"},"check":true},
 {"name":"full-p8-K2","planners":8,"env":{"KVD3":"K=2"},"check":true},
 {"name":"beside-p8-K3","planners":8,"grid_cols":[8,11],"check":true},
 {"name":"beside-p16-K2","planners":16,"env":{"KVD3":"K=2"},"grid_cols":[8,11],"check":true},
 {"name":"beside-p8-K2","planners":8,"env":{"KVD3":"K=2"},"grid_cols":[8,11],"check":true}
]'
scripts/run_safe_pytest.sh tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_ablate -s --tb=short > $S/kvd_sweep.log 2>&1
echo "SWEEP_EXIT=$?" >> $S/kvd_sweep.log
grep "KVDA" $S/kvd_sweep.log > $S/kvd_sweep_summary.log
