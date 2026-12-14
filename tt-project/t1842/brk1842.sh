#!/bin/bash
# t1842: what the box's device broker runs: job1842.sh, with its log and exit code in files the sender reads.
# A SIGTERM of the broker is passed on, so the job ends at its next clip boundary (exit 7: send it again).
# Use: brk1842.sh <job name> <tree folder> <budget s> <arm> [<arm> ...]
Q=/mnt/raid/smarton/fasth3-d30u08/t1842; JT=$1; shift
T1809_JOB=$JT bash $Q/bin/job1842.sh "$@" > $Q/jobs/$JT.log 2>&1 &
PID=$!; trap 'kill -TERM $PID 2> /dev/null' TERM INT HUP
wait $PID; rc=$?
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
echo $rc > $Q/jobs/$JT.rc; tail -n 4 $Q/jobs/$JT.log | cut -c1-300
exit $rc
