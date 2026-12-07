#!/bin/bash
# Task #1431's copy of harness/templates/blx04-submit.sh (task #1359's template): only the names changed.
# From t1356's copy (task 1324's copy of t1109/blx04-submit.sh; preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run1431.sh ends every job itself before its limit: 600 s, never more (user msg #945).
# The device lock ranks the chains (fasth3-blx04-locked-run, inside the lock, refuses with exit 75 while a chain of
# a better rank waits), and the broker itself is first in, first out. Nothing here goes around the lock.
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
# Coordinator's update of 12-07 09:40 PST: the jobs of the HyperFlow Flash tasks (#1444, #1445, #1446; labels start
# with `flash`) go first among FastH3's: no submit of this task's while one of them waits in the broker's line.
fl=$(tt-device-mcp status 40 2>/dev/null | grep -E ' queued +- ' | grep -E -i -c 'flash|t144[456]') || true
[ "${fl:-0}" = 0 ] || { echo "blx04: $fl job(s) of the HyperFlow Flash tasks wait in line: no submit of task 1431's meanwhile"; exit 75; }
# Host load: job 620 (load 204 at its start) spent its 570 s on the model load and made no clip; jobs at 69-123 made 7-15.
ld=$(cut -d. -f1 /proc/loadavg)
[ "${ld:-0}" -lt 150 ] || { echo "blx04: host load $ld (1 min) is over 150: a job now would make no clip (job 620)"; exit 75; }
LINT_CAP=$CAP $R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
# The FastH3 queue check runs inside the lock (fasth3-blx04-locked-run, correction #1295): chains that start together
# take the lock one at a time and each sees the jobs the ones before it queued.
out=$(cd "$WD" && ttp lock blx04-device -- $R/bin/fasth3-blx04-locked-run "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1) && rc=0 || rc=$?
echo "$out"; [ $rc = 0 ] || exit $rc
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
