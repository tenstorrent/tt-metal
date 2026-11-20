#!/bin/bash
# t701: submit one run701.sh job to blx06's broker (preemptable, -t 1400; the job ends itself by 1180 s).
# Prints job=<id>. Exit 75: the box is busy, held or not allowed now; any other non-zero: refused.
set -o pipefail
J=${1:?job}
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t701; H=$P/tt-project/harness; WD=/home/smarton/fasth3/data/t701
SH=$D/blx06-sh.sh; ENVF=$D/env701.yaml; CMD="bash $D/run701.sh $J"
[ "${TTP_NO_DEVICE:-0}" = 1 ] && { echo "TTP_NO_DEVICE=1: this run holds no device"; exit 75; }
cd $P
ttp occupancy blx06 --step test >/dev/null 2>&1 || { echo "blx06 occupancy check rc $? (a live stream holds it)"; exit 75; }
$H/bin/fasth3-box-health blx06 >/dev/null 2>&1 || { echo "blx06 box health rc $?"; exit 75; }
st=$($SH tt-device-mcp status 12) || { echo "blx06 broker status failed"; exit 75; }
echo "$st" | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/' && { echo "a FastH3 job is already running or queued on blx06"; exit 75; }
# device-lint.sh does not carry LINT_CAP to a remote host, so run the same lint there with the cap FastH3's e2e
# broker jobs may set (lint.sh: LINT_CAP up to 1800, decision 2026-11-13).
ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06 "LINT_CAP=1400 bash -s -- --device $(printf '%q ' --workdir $WD --env $ENVF \
  --timeout 1400 --needs $D/test_t701_drive.py,$P/python_env/bin/activate,/home/smarton/models/minimax-h3/transformer t701 $CMD)" \
  < $H/templates/blx03-runner/lint.sh || { echo "device lint refused (rc $?)"; exit 1; }
out=$(ttp lock blx06-device -- $SH tt-device-mcp run-bg -w $WD -e $ENVF -t 1400 --preemptable "'$CMD'" 2>&1); rc=$?
echo "$out" | tail -5 | cut -c1-300
[ $rc = 75 ] && exit 75
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || { echo "no job id (rc $rc)"; exit 1; }
echo "job=$id"
