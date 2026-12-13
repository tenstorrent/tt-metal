#!/bin/bash
# Task 1717 tip job (coordinator update 19:25 PST 12-12): one process on a tree of the landed tip a03c58046a92
# (git archive of that commit) over build 7521c0d87053 (fasth3-build's key for the tip; it holds the changed
# tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp, which the device compiles at open). The same settings and
# clip order as the after arm of job 658: warmup(rungs=...) for 77824 and 79872, then anc-s42 and a5-s42, each the first
# request at its padded length. The verdict (bytes against job 658, the exit at device close, which dispatch kernel was
# compiled) is tipverdict1717.py's, run by the chain after the job, off the device.
# Usage: runtip1717.sh <budget s, 150..570>. Exit codes are run1717.sh's (0 done, 7 stopped or out of time: send again).
set -uo pipefail
Q=/home/smarton/fasth3/data/t1717; D=$Q/job; SHA=a03c58046a92; B=/home/smarton/fasth3/data/builds/7521c0d87053
[ "$(cat $Q/tree-$SHA/COMMIT 2>/dev/null)" = $SHA ] || { echo "T1717_INPUT tree-$SHA is not the landed tip"; exit 3; }
( cd $Q/tree-$SHA && sha256sum -c --quiet $D/tip-$SHA.sha256 ) || { echo "T1717_INPUT tree-$SHA differs from the landed tip"; exit 3; }
( cd $B && grep cq_dispatch_subordinate $D/tip-$SHA.sha256 | sha256sum -c --quiet ) || { echo "T1717_INPUT build $B has another dispatch kernel source"; exit 3; }
echo "TIPHEAD tree-$SHA and build 7521c0d87053 hold the landed tip's pipeline and dispatch kernel source"
export T1707_SERVE=1 T1717_WARM=77824:anc,79872:a5
exec bash $D/run1717t.sh "${1:-570}" anc-s42,a5-s42 tip:$SHA ${2:-}
