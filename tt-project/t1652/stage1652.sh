#!/bin/bash
# Task 1652 step 1: copy the window-read hook and its env file to the lane (files only: no device, no lock).
# Usage: stage1652.sh   (lane yyz2-d30u08; job1637.sh and drive1637.py of task 1637 are already there)
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); A=yyz2-d30u08; F=/mnt/raid/smarton/fasth3-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
$SSH $A "test -e $F/READY && test -x $F/bin/job1637.sh && test -s $F/in/drive1637.py" < /dev/null || { echo "STAGE_FAIL: $A is not READY or lacks job1637.sh / drive1637.py"; exit 3; }
rsync -a -e "$SSH" $H/hook1652.py $A:$F/in/hook1652.py || exit 4
rsync -a -e "$SSH" $H/t1652-win.env $A:$F/tasks/t1652-win.env || exit 4
want=$(cat $H/hook1652.py $H/t1652-win.env | sha256sum | cut -c1-64)
have=$($SSH $A "cat $F/in/hook1652.py $F/tasks/t1652-win.env | sha256sum | cut -c1-64" < /dev/null)
[ "$want" = "$have" ] || { echo "STAGE_FAIL: sha differs on $A"; exit 5; }
echo "STAGED $A ${want:0:12}"
