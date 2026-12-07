#!/bin/bash
# t1424 wait: wait1424b.sh   (read-only, run from /home/smarton/fasth3/tt-metal, under a minute)
# After the device-line trim of 04:35 PST 12-07 only the 11-15 chain (c1424T1115) is left. Passes when that chain ended
# and the detached rows step (rows1424T of run 5176, started ahead of the job) ended or is gone. Prints probe1424.sh's
# line: the broker read afresh, with the read time.
D=tt-project/t1424; RC=tt-project/state/runs/5176/rows1424T.rc
out=$(bash $D/probe1424.sh c1424T1115); rc=$?
[ $rc = 0 ] || { echo "$out"; exit 1; }
r=$(timeout 30 tt-project/harness/bin/ttp detach --check $RC 2>&1); rc=$?; r=${r:0:200}
[ $rc = 1 ] && { echo "waiting: rows step after the chain ($r); $out"; exit 1; }
echo "$out rows step: $r"; exit 0
