#!/bin/bash
# Task 2055: tt-project/t2055/blx04-submit.sh, a copy of tt-project/harness/templates/blx04-submit.sh (task #1359's
# template) with only the names changed (task t2055, run2055.sh) and the blx04 reason and due time set below.
# From t1356's copy (task 1324's copy of t1109/blx04-submit.sh; preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# SPREAD OVER EVERY USABLE BOX (correction #4346): a FastH3 device job goes first to a lane whose READY file exists
# (harness bin/fasth3-lanes.txt: alias, lock name, folder, and which box takes what; then the guest boxes it lists); exabox (tt-project/exabox/submit.sh)
# is a bonus, never a wait. This script is for the job that goes to blx04, the dev box, one FastH3 job at a time: set
# FASTH3_BLX04_REASON=<why> (device-lint.sh refuses with exit 75 without it, while another owner's job waits in blx04's
# queue, and while another FastH3 job runs or waits there). The spec carries a `blx04 reason:` line. Both arms of an A/B
# run in the same job on the same box. CPU renders and check suites: yyz2-c31u02 or a lane's host CPUs, never blx04.
# A reboot or power cycle is asked of the BMC bot through the Slack connector (user msg 4377), never done here.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
# Box hours (task #1715): the chain driver sets CHAIN_BOX=blx04 CHAIN_TASK=<task id> before chain_job; chainlib.sh then
# appends the job's seconds with `bin/fasth3-box-hours add`. A job sent here because the route to a guest box is down says so in the reason.
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run2055.sh ends every job itself before its limit: 600 s, never more (user msg #945).
# The device lock ranks the chains (fasth3-blx04-locked-run, inside the lock, refuses with exit 75 while a chain of
# a better rank waits), and the broker itself is first in, first out. Nothing here goes around the lock.
export FASTH3_BLX04_REASON="${FASTH3_BLX04_REASON:-message id 7046 names blx04 (Run it when blx04 or another box is free); yyz2-c21u08 carries two other FastH3 device tasks at its label cap and another project reported a chip fault there at about 21:58 PST 12-16}"
export FASTH3_BLX04_DUE="${FASTH3_BLX04_DUE:-00:45}"
# Promised time (task #1977): FASTH3_BLX04_DUE=HH:MM (home zone), from the spec's `blx04 due:` line, passes to the last-resort check, which lets the chain promised earliest go first.
export FASTH3_BLX04_DUE=${FASTH3_BLX04_DUE:-} FASTH3_BLX04_TASK=${FASTH3_BLX04_TASK:-$(sed -n 's#^ttp/t\([0-9]*\)-.*#\1#p' <<< "$TASK")}
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
# No task-holds-a-device check in this script: FastH3 device tasks hold no blx04 tag (coordinator's
# decision of 12-05; settled for tasks #1203, #1342, #1351, #1352, #1356, #1357): admission is the broker,
# device-lint.sh (which also runs the disk check, bin/fasth3-blx04-disk) and the lock below.
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
# A blx04 window of sulphur's (its state/window<msg>/hold_window.sh) cancels every FastH3 job still queued, and the
# health and stream checks do not show it (unit mk10b's jobs 385, 392, 397, 09:00-09:11 PST 11-29): no submit meanwhile.
! [ -n "$(grep -lsa 'state/window[0-9]*/hold_windo[w]\.sh' /proc/[0-9]*/cmdline 2>/dev/null | head -1)" ] || { echo "blx04: a window of sulphur's is open (hold_window.sh runs): a queued job would be cancelled"; exit 75; }
LINT_CAP=$CAP $R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
# The FastH3 queue check runs inside the lock (fasth3-blx04-locked-run, correction #1295): chains that start together
# take the lock one at a time and each sees the jobs the ones before it queued.
out=$(cd "$WD" && ttp lock blx04-device -- $R/bin/fasth3-blx04-locked-run "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1) && rc=0 || rc=$?
echo "$out"; [ $rc = 0 ] || exit $rc
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
