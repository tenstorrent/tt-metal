#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
$S/real_dump.sh
W=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
cd $W
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_dumps
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
scripts/run_safe_pytest.sh tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short > $S/pvd.log 2>&1
echo "PVD_EXIT=$?" >> $S/pvd.log
