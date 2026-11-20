#!/bin/bash
# t731e: submit one run731e.sh arm to blx06's broker (preemptable, -t 600; the job ends itself by 540 s).
# Prints job=<id>. Exit 75: the box is busy, held or not allowed now; any other non-zero: refused.
set -o pipefail
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t731e; D2=$P/tt-project/t702; H=$P/tt-project/harness; WD=/home/smarton/fasth3/data/t731e
SH=$D2/blx06-sh.sh; ENVF=$D2/env702.yaml; CMD="bash $D/run731e.sh $J"
cd $P
ttp occupancy blx06 --step test >/dev/null 2>&1 || { echo "blx06 occupancy check rc $? (a live stream holds it)"; exit 75; }
$H/bin/fasth3-box-health blx06 >/dev/null 2>&1 || { echo "blx06 box health rc $?"; exit 75; }
st=$($SH tt-device-mcp status 12) || { echo "blx06 broker status failed"; exit 75; }
echo "$st" | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/' && { echo "a FastH3 job is already running or queued on blx06"; exit 75; }
$H/templates/device-lint.sh g14blx06 --workdir $WD --env $ENVF --timeout 600 \
  --needs $D/test_t731e_drive.py,$P/python_env/bin/activate,/home/smarton/models/minimax-h3/transformer t731 $CMD \
  || { echo "device lint refused (rc $?)"; exit 1; }
out=$(ttp lock blx06-device -- $SH tt-device-mcp run-bg -w $WD -e $ENVF -t 600 --preemptable "'$CMD'" 2>&1); rc=$?
echo "$out" | tail -5 | cut -c1-300
[ $rc = 75 ] && exit 75
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || { echo "no job id (rc $rc)"; exit 1; }
echo "job=$id"
