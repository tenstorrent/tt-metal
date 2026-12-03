#!/bin/bash
# t1123 copy of t979/blx04-submit.sh (preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run1123.sh ends every job itself before its limit: 600 s, never more (user msg #945).
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
# Hold for the order of 05:12 PST 12-03 (message id 2779, the LCM sampler; update to task #1197's spec): no new blx04
# job of this task while the LCM device task #1230 has not written its last row. The chains call this script afresh
# for every submit and retry a refused one every minute (CHAIN_SUBMIT_TRIES=1000), so a sequence that is running
# waits here by itself and goes on when the file is there. Lifted only by that file or a later spec line.
[ -e /home/smarton/fasth3/private/urgent-2779-rows-out ] || { echo "hold for message id 2779: /home/smarton/fasth3/private/urgent-2779-rows-out absent"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
# At most one job of this task waits in blx04's queue (coordinator update of 07:20 PST 12-02 on the user's order of
# 06:13 PST, message id 2483: FastH3's eight waiting places go first to the pairs with the four speed defaults off).
# A running job of ours does not count. Chains call this script afresh for every submit, so the chains already running
# take the rule too; the flock makes two chains that submit together see each other's job.
exec 9>> "$P/t1123/chains/.submit.lock"; flock -w 120 9 || { echo "t1123: another submit of this task is still in progress"; exit 75; }
W=$(tt-device-mcp status 2> /dev/null | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 ~ /^[0-9]+$/ && /tt-project\/t1123\// { printf "%s ", $2 }')
[ -z "$W" ] || { echo "t1123: job ${W% } of this task already waits on blx04: at most one of its jobs waits at a time"; exit 75; }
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
