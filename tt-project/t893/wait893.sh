#!/bin/bash
# t893 wake probe (read-only, run from the project root): wait893.sh [10fast|10|end]
# Exit 0 once the stage's marker is there (10fast: the 10 s Sol cells have clips, fast scores, audio and images;
# 10: all their dimensions; end: post-processing ended), or the chain gave up on the 10 s Sol set, or the
# post-processing job is no longer running; else 1.
R=/home/smarton/fasth3/data/t893; G=/home/smarton/fasth3/tt-metal
case ${1:-10fast} in 10fast) m=$R/post10fast.done;; 10) m=$R/post10.done;; *) m=$R/post.done;; esac
clips=$(ls $R/out/f243_*_sol/*.mp4 2>/dev/null | wc -l); all=$(ls $R/out/f*/*.mp4 2>/dev/null | wc -l)
fast=$(grep -l '^VB ' $R/vb/f243_*_sol__*.fast.log 2>/dev/null | wc -l); logs=$(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l)
echo "t893 waits on ${1:-10fast}: 10 s Sol cells $clips of 20 clips, $fast of 20 fast scores; all cells $all of 60 new clips, $logs of 240 score logs"
[ -e $m ] || [ -e $R/post.done ] || [ -e $R/fail-s243 ] && exit 0
$G/tt-project/harness/bin/ttp detach --check $G/tt-project/state/runs/3281/post893b.rc > /dev/null 2>&1
[ $? != 1 ]
