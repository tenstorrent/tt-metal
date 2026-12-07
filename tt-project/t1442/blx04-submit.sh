#!/bin/bash
# TEMPLATE (task #1359): copy as tt-project/t<TASKID>/blx04-submit.sh and change only the names marked <...>.
# From t1356's copy (task 1324's copy of t1109/blx04-submit.sh; preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run1442.sh ends every job itself before its limit: 600 s, never more (user msg #945).
# The device lock ranks the chains (fasth3-blx04-locked-run, inside the lock, refuses with exit 75 while a chain of
# a better rank waits), and the broker itself is first in, first out. Nothing here goes around the lock.
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
# Coordinator's update of 09:57 PST 12-07 (message id 3774; added to the template copy for it): HyperFlow Flash's jobs
# go first among FastH3's. Since 12:10 PST 12-07 (message id 3833) no submit waits for a `flash` job any more; at most
# one job of this task waits in line: gate1442.sh reads the broker's job rows; the flock lets the chains pass one at a time.
exec 9> /home/smarton/fasth3/data/t1442/tmp/submit.lock
flock -w 45 9 || { echo "t1442 gate: another chain of task 1442 is submitting"; exit 75; }
$P/t1442/gate1442.sh || exit 75
# Coordinator's update of 11:05 PST 12-07 (message id 3815): the LightX2V arm is read and posted first. A submit of
# chain cH waits while chain cL is alive (its pid file names a chain1442.sh cL process).
case "$ID" in t1442-cH*)
  p=$(cat $P/t1442/cL.pid 2>/dev/null || true)
  if [ -n "$p" ] && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "chain1442.sh cL "; then
    echo "t1442 gate: arm L goes first (update of 11:05 PST 12-07): no submit for arm H while chain cL runs"; exit 75
  fi ;;
esac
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
