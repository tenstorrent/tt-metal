#!/bin/bash
# t1280 copy of t1271's blx04-submit.sh. With T1280_PAIR=1 (the 8+3 Euler-against-LCM pair, user message id 2955: the
# project's most urgent jobs) it does not wait for task 1253's jobs and is exempt from FastH3's own WAIT_CAP and
# TASK_CAP: the submit goes to the broker itself, under the same lock, preemptable, and waits its turn in the broker's
# FIFO line like every other job (as t1253/blx04-submit.sh does). Without it (arm S) it is t1271's copy: it waits
# while a job of task 1253 is running or queued and submits through fasth3-blx04-locked-run. Below: t1271's text.
# t1271 copy of t1260's blx04-submit.sh, with one more refusal: while a job of task 1253 is running or queued on
# blx04 (task 1271's spec: submit only when the broker shows none). Below: the text of the copy it came from.
# t1260 copy of t1249's copy of t1236's copy of t1109/blx04-submit.sh (preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run1236.sh ends every job itself before its limit: 600 s, never more (user msg #945).
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
# A blx04 window of sulphur's (its state/window<msg>/hold_window.sh) cancels every FastH3 job still queued, and the
# health and stream checks do not show it (unit mk10b's jobs 385, 392, 397, 09:00-09:11 PST 11-29): no submit meanwhile.
! [ -n "$(grep -lsa 'state/window[0-9]*/hold_windo[w]\.sh' /proc/[0-9]*/cmdline 2>/dev/null | head -1)" ] || { echo "blx04: a window of sulphur's is open (hold_window.sh runs): a queued job would be cancelled"; exit 75; }
st=$(tt-device-mcp status 2>/dev/null) || { echo "blx04: the broker's job list cannot be read"; exit 75; }
[ "${T1280_PAIR:-0}" = 1 ] || ! echo "$st" | awk '/^RECENT/ { exit } { print }' | grep -q 'tt-project/t1253/' || { echo "blx04: a job of task 1253 is running or queued: task 1280's arm S submits after it"; exit 75; }
LINT_CAP=$CAP $R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
# The FastH3 queue check runs inside the lock (fasth3-blx04-locked-run, correction #1295): chains that start together
# take the lock one at a time and each sees the jobs the ones before it queued.
if [ "${T1280_PAIR:-0}" = 1 ]; then
  out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1) && rc=0 || rc=$?
else
  out=$(cd "$WD" && ttp lock blx04-device -- $R/bin/fasth3-blx04-locked-run "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1) && rc=0 || rc=$?
fi
echo "$out"; [ $rc = 0 ] || exit $rc
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
