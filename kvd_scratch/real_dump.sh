#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/pr-67278
cd $W
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W SCRATCH_DUMP_TOPK=$S/topk_dumps
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR scripts/run_safe_pytest.sh --run-all \
  models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf \
  -k "no_indexer" -vvv -s --tb=short > $S/real_dump.log 2>&1
echo "EXIT=$?" >> $S/real_dump.log
