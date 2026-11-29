#!/bin/bash
# usage: kvd_run.sh <log> <pytest args...>  (kv-dispatch-glm worktree, KVD_DESIGN=3)
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
log=$1; shift
cd $W
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W KVD_DESIGN=${KVD_DESIGN:-3}
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
scripts/run_safe_pytest.sh --run-all "$@" > $S/$log 2>&1
echo "EXIT=$?" >> $S/$log
