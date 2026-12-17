#!/bin/bash
# Task 2058 retry_when (read only): exit 0 once the chain ended, a step failed since the last hand-off, or the first
# six steps are through (the 4 s Flash pilot on its four arms, his dense and his Sol HyperFlow at 10 s); else the detach check.
Q=/home/smarton/fasth3/data/t2058
RC=${1:?rc file of the detached chain}
[ -e $Q/chain.done ] && { echo "t2058: the chain ended"; exit 0; }
if [ -e $Q/woke-mark ] && [ -n "$(find $Q/out -maxdepth 2 -name 'failed-*' -newer $Q/woke-mark 2>/dev/null | head -1)" ]; then
  echo "t2058: a step failed"; exit 0
fi
if [ ! -e $Q/woke-first ] && { [ -e $Q/out/hhs/complete-p10 ] || [ -e $Q/out/hhs/failed-p10 ]; }; then
  echo "t2058: the pilot arms and both HyperFlow rows of his stack are in"; exit 0
fi
if [ ! -e $Q/woke-pair ] && { [ -e $Q/out/pair/complete-pt ] || [ -e $Q/out/pair/failed-pt ]; }; then
  echo "t2058: the same-submit pair (text, his Sol beside ours with his Sol settings) is in"; exit 0
fi
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $RC
