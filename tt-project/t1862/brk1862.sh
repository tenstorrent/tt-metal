#!/bin/bash
# t1862: the broker's command (from tt-project/t1842/brk1842.sh). Runs job1862.sh, passes a stop on, writes the job's log
# and its true exit code under jobs/.   brk1862.sh <job name> <tree folder name> <budget s> [ref] [plain]
Q=/mnt/raid/smarton/fasth3-d30u08/t1842; JT=$1; shift
T1809_JOB=$JT bash $Q/bin/job1862.sh "$@" > $Q/jobs/$JT.log 2>&1 &
PID=$!; trap 'kill -TERM $PID 2> /dev/null' TERM INT HUP
wait $PID; rc=$?
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
echo $rc > $Q/jobs/$JT.rc; tail -n 4 $Q/jobs/$JT.log | cut -c1-300
exit $rc
