#!/bin/bash
# t806: retry_when of the resubmitted FF up zone profile run (resubmit.sh records its name). Read-only.
# Exit 0 = the exabox run ended, 1 = not yet, 255 = exabox alias down, 2 = no recorded run (wake).
O=/home/smarton/fasth3/data/t806
cd /home/smarton/fasth3/tt-metal || exit 2
run=$(cat $O/run.txt 2>/dev/null)
[ -n "$run" ] || { echo "t806: no run recorded in $O/run.txt"; exit 2; }
timeout 50 tt-project/exabox/submit.sh status "$run" > /dev/null 2>&1; rc=$?
[ $rc = 124 ] && rc=255
echo "t806: exabox run $run status rc=$rc (0 ended, 1 running, 255 alias down)"
exit $rc
