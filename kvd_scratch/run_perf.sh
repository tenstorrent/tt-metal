#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/pr-67278
until grep -q BUILD_EXIT $S/setup.log; do sleep 30; done
grep BUILD_EXIT=0 $S/setup.log || exit 1
cd $W
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
for i in 1 2; do
  TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR scripts/run_safe_pytest.sh \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf \
    -k "no_indexer and warm" -vvv -s --tb=short > $S/perf_run$i.log 2>&1
  echo "RUN$i_EXIT=$?" >> $S/perf_status.log
done
echo DONE >> $S/perf_status.log
