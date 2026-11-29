#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/pr-67278
cd $W
FILES="models/demos/deepseek_v3_d_p/tests/sparse_mla/perf_cases.py models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py models/demos/deepseek_v3_d_p/utils/test_utils.py"
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
run() {  # tag ref
  git checkout -q $2 -- $FILES
  TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR scripts/run_safe_pytest.sh \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf \
    -k "no_indexer and warm" -vvv -s --tb=short > $S/ab_$1.log 2>&1
  echo "$1: $(grep -h 'warm untraced:\|warm traced:' $S/ab_$1.log | sed 's/;.*//' | tr '\n' ' ')" >> $S/ab_summary.log
}
run main1 origin/main; run pr1 HEAD; run main2 origin/main; run pr2 HEAD
git checkout -q HEAD -- $FILES
git status --short >> $S/ab_summary.log
echo DONE >> $S/ab_summary.log
