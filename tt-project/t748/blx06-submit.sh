#!/bin/bash
# t748: submit one run748.sh arm to blx06's broker (tt-project/t731e/blx06-submit.sh's checks). Prints job=<id> for
# chain_job. Exit 75 = blx06 busy, held or unreachable (chain_job tries again); 1 = refused by the lint or no job id.
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t748; D2=$P/tt-project/t702; H=$P/tt-project/harness; WD=/home/smarton/fasth3/data/t748
SH=$D2/blx06-sh.sh; ENVF=$D2/env702.yaml; CMD="bash $D/run748.sh $J"
cd $P
ttp occupancy blx06 --step test >/dev/null 2>&1 || { echo "blx06 occupancy check rc $? (a live stream holds it)"; exit 75; }
$H/bin/fasth3-box-health blx06 >/dev/null 2>&1 || { echo "blx06 box health rc $?"; exit 75; }
st=$($SH tt-device-mcp status 12) || { echo "blx06 broker status failed"; exit 75; }
echo "$st" | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/' && { echo "a FastH3 job is already running or queued on blx06"; exit 75; }
$H/templates/device-lint.sh g14blx06 --workdir $WD --env $ENVF --timeout 600 \
  --needs $D/test_t748_drive.py,$P/python_env/bin/activate,$P/tt-project/worktrees/t748/T748_STAGED t748 $CMD \
  || { echo "device lint refused (rc $?)"; exit 1; }
out=$(ttp lock blx06-device -- $SH tt-device-mcp run-bg -w $WD -e $ENVF -t 600 --preemptable "'$CMD'" 2>&1); rc=$?
echo "$out" | tail -5 | cut -c1-300
[ $rc = 75 ] && exit 75
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || { echo "no job id (rc $rc)"; exit 1; }
echo "job=$id"
