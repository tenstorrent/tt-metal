#!/bin/bash
# t1016: one `ttp progress report` when exabox scoring job 244042 is over: the first job the queueing route
# (msg 1027) submitted, for task 1007's qr4l.fast.list. Model-free: waits for the list's driver to end, then reads
# the job's row from the cluster's records (submit.sh jobs, which also refreshes JOBS.md) and the driver's log.
# Starts no scoring and stops nothing. Safe to run twice (same report key).
ROOT=/home/smarton/fasth3/tt-metal
PID=${1:-1014188} JOB=${2:-244042} LOG=${3:-/home/smarton/fasth3/data/t1007/post/qr4l.fast.log}
while grep -qs fasth3-score-exabox /proc/$PID/cmdline; do sleep 30; done
row=$(cd $ROOT && timeout 300 tt-project/exabox/submit.sh jobs 2> /dev/null | grep "^| $JOB " | tr -s ' ')
here=$(grep -c 'blx04, its exabox job had not started' "$LOG")
there=$(grep -c "(exabox job $JOB on " "$LOG")
bad=$(grep -c 'FAILED' "$LOG")
end=$(grep -E "exabox job $JOB (had not started|ran out of time)" "$LOG" | tail -1 | sed 's/^fasth3-score: //')
text="exabox scoring job $JOB (task 1007, qr4l.fast.list, 6 clips): $there clip(s) scored on exabox, $here on blx04 while it waited in Slurm's queue, $bad failed line(s). ${end:+$end. }Cluster record: ${row:-not read (connection down or lock busy)}"
echo "$text"
$ROOT/tt-project/harness/bin/ttp progress report result --key exabox-scoring-end "$text"
