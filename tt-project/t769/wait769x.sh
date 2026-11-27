#!/bin/bash
# wait769x.sh <exabox run>: read-only wait probe for t769's batched exabox runs. Exit 0 = wake: the run has ended,
# or the detached submit of run Y (submit-y2 of run 3024) failed. Exit 1 while it is queued or running, 255 while
# exabox cannot be reached.
S=/home/smarton/fasth3/tt-metal/tt-project/exabox/submit.sh
Y=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3024/submit-y2.rc
if [ -e $Y ] && ! grep -qx 0 $Y; then echo "t769: run Y's submit failed (rc $(head -c 20 $Y)): wake"; exit 0; fi
timeout 50 $S status "${1:?run name}" > /dev/null 2>&1
case $? in
0) echo "t769: exabox run $1 has ended"; exit 0;;
1) echo "t769: exabox run $1 is still queued or running"; exit 1;;
*) echo "t769: exabox cannot be reached"; exit 255;;
esac
