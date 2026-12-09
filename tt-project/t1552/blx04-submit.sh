#!/bin/bash
# Task copy of the harness's submit template for the device box; only the names differ.
# Submits one spec (fields ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a preemptable job of the device box's
# broker, run on the box itself.
# Refuses while device work is stopped (no state/user-backup-done), unless the box-health check passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: <this script> <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
spec_field() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(spec_field WORKDIR); ENV=$(spec_field ENV); TO=$(spec_field TIMEOUT); CMD=$(spec_field CMD); NEEDS=$(spec_field NEEDS); TASK=$(spec_field TASK); ID=$(spec_field ID)
# The job script ends every job itself before its limit: 600 s is the most a spec may ask for.
# The device lock ranks the chains (the locked-run helper, inside the lock, refuses with exit 75 while a chain of
# a better rank waits), and the broker itself is first in, first out. Nothing here goes around the lock.
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
# No task-holds-a-device check in this script: FastH3 device tasks hold no device tag, so admission is the
# broker, device-lint.sh (which also runs the disk check) and the lock below.
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
# An open device window of sulphur's (its state/window<msg>/hold_window.sh) cancels every FastH3 job still queued,
# and the health and stream checks do not show it: no submit while one is open.
! [ -n "$(grep -lsa 'state/window[0-9]*/hold_windo[w]\.sh' /proc/[0-9]*/cmdline 2>/dev/null | head -1)" ] || { echo "blx04: a window of sulphur's is open (hold_window.sh runs): a queued job would be cancelled"; exit 75; }
LINT_CAP=$CAP $R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
# The FastH3 queue check runs inside the lock (the locked-run helper): chains that start together
# take the lock one at a time and each sees the jobs the ones before it queued.
out=$(cd "$WD" && ttp lock blx04-device -- $R/bin/fasth3-blx04-locked-run "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1) && rc=0 || rc=$?
echo "$out"; [ $rc = 0 ] || exit $rc
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
