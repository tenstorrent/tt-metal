#!/bin/bash
# t1261 copy of t1123/blx04-submit.sh (preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run1261.sh ends every job itself before its limit: 600 s, never more (user msg #945).
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
# Line rule of task #1261's spec: the jobs of the two urgent orders (message ids 2848 and 2867: tasks #1252, #1253 and
# the stream chain check, task #1260) and base H3 jobs (task #1257) go ahead of ours. No submit while blx04's queue
# shows a waiting job of those tasks; the chain calls this script afresh for every submit and retries a refused one
# every minute, so it waits here by itself.
AHEAD=$(tt-device-mcp status 2> /dev/null | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 ~ /^[0-9]+$/ && /tt-project\/t(1252|1253|1257|1260)\// { printf "%s ", $2 }')
[ -z "$AHEAD" ] || { echo "t1261 line rule: job ${AHEAD% } of tasks 1252, 1253, 1257 or 1260 waits on blx04: ours is not submitted yet"; exit 75; }
# Steer of 13:29 PST 12-03: no submit while a job of task #1253 runs either (its waiting jobs are covered above).
RID=$(tt-device-mcp status 2> /dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }')
if [ -n "$RID" ] && tt-device-mcp status -j "$RID" 2> /dev/null | grep -q 'tt-project/t1253/'; then
  echo "t1261 line rule: job $RID of task 1253 runs on blx04: ours is not submitted yet"; exit 75
fi
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
# At most one job of this task waits in blx04's queue; a running job of ours does not count.
exec 9>> "$P/t1261/chains/.submit.lock"; flock -w 120 9 || { echo "t1261: another submit of this task is still in progress"; exit 75; }
W=$(tt-device-mcp status 2> /dev/null | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 ~ /^[0-9]+$/ && /tt-project\/t1261\// { printf "%s ", $2 }')
[ -z "$W" ] || { echo "t1261: job ${W% } of this task already waits on blx04: at most one of its jobs waits at a time"; exit 75; }
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
# A blx04 window of sulphur's (its state/window<msg>/hold_window.sh) cancels every FastH3 job still queued, and the
# health and stream checks do not show it (unit mk10b's jobs 385, 392, 397, 09:00-09:11 PST 11-29): no submit meanwhile.
! [ -n "$(grep -lsa 'state/window[0-9]*/hold_windo[w]\.sh' /proc/[0-9]*/cmdline 2>/dev/null | head -1)" ] || { echo "blx04: a window of sulphur's is open (hold_window.sh runs): a queued job would be cancelled"; exit 75; }
LINT_CAP=$CAP $R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
# The FastH3 queue check runs inside the lock (fasth3-blx04-locked-run, correction #1295): chains that start together
# take the lock one at a time and each sees the jobs the ones before it queued.
out=$(cd "$WD" && ttp lock blx04-device -- $R/bin/fasth3-blx04-locked-run "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1 9>&-) && rc=0 || rc=$?
echo "$out"; [ $rc = 0 ] || exit $rc
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
