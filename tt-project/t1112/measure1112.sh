#!/bin/bash
# measure1112.sh <clip.mp4>...   bgkept.py (the task's copy of the measure) on exported clips, through fasth3-cpu,
# python -I, run from an empty scratch folder. Prints bgkept's own lines. Run only after the stills read of each clip
# is written in reads.txt (RULE.txt point 1).
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; export TTP_TASK_ID=${TTP_TASK_ID:-1112}
S=$(mktemp -d /tmp/t1112m.XXXXXX); cd $S
$G/tt-project/harness/bin/fasth3-cpu $G/python_env/bin/python -I $G/tt-project/t1112/bgkept.py "$@"; rc=$?
cd /; rmdir $S 2>/dev/null || true; exit $rc
