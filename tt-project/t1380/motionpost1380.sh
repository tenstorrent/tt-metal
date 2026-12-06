#!/bin/bash
# on_pass step of task #1380's wait: post the motion row of every shape that has its 6 scores (one note a shape).
export PATH=/home/smarton/fasth3/tt-metal/tt-project/harness/bin:$PATH
cd /home/smarton/fasth3/tt-metal || exit 1
python3 -I tt-project/t1380/motionpost1380.py --all --post
rc=$?
# 3 = a shape still lacks scores: the others are posted, the wait goes on. That is not a failure of this step.
[ "$rc" = 3 ] && exit 0
exit $rc
