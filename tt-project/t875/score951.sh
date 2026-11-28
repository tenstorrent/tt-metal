#!/bin/bash
# score951.sh a|b: task 951's rest of the eros243f4 VBench passes (10Eros-Max 10 s, 4 forwards), on blx04's
# 4 scoring places: exabox has no usable node (bh-glx-120-a06u08 left partition bh_wan_machines, 11-28).
#   a: motion_smoothness of default and first 2 (10 passes), then the first-3 arm's 5 clips (all dimensions)
#   b: dynamic_degree of default and first 2 (10 passes)
# Two calls at most, each one clip at a time. A rerun resumes: fasth3-score skips a log that has its `VB ` line.
set -u
R=/home/smarton/fasth3/data/t875
S=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score
rc=0
case ${1:-} in
  a)
    "$S" --local --list $R/vb-eros243f4.motion.list || rc=1
    "$S" --local --list $R/vb-eros243f4k3.list || rc=1
    ;;
  b) "$S" --local --list $R/vb-eros243f4.dynamic.list || rc=1 ;;
  *) echo "usage: score951.sh a|b" >&2; exit 2 ;;
esac
exit $rc
