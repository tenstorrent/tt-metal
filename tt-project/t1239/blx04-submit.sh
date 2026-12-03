#!/bin/bash
# t1187 copy of t1109/blx04-submit.sh (preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK); ID=$(get ID)
# run1187.sh ends every job itself before its limit: 600 s, never more (user msg #945).
CAP=600
[ "$TO" -le $CAP ] || { echo "TIMEOUT $TO over $CAP"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
# urgent order of message id 2848 (coordinator update, 10:16 PST 12-03): no new blx04 job of this task until its jobs are in or 11:45 PST 12-03
[ -e /home/smarton/fasth3/private/urgent-2848-submitted ] || [ "$(date +%s)" -ge 1796327100 ] || { echo "hold for the urgent order of message id 2848 (until /home/smarton/fasth3/private/urgent-2848-submitted exists or 11:45 PST 12-03): no submit"; exit 75; }
# task #1239's disk gate (the job script carries none): the 300 G floor, and no new weight leaf unless 372 GiB are free on /home
$R/bin/fasth3-blx04-disk > /dev/null || { echo "blx04 disk floor not met (fasth3-blx04-disk)"; exit 75; }
LEAFD=/home/smarton/fasth3/data/t1239/dit_cache/minimax-h3/comfy_pruned_s3_$(stat -Lc %s /home/smarton/models/sulphur-3/s3.safetensors)_resident_adaln
FREE=$(df -B1 --output=avail /home | tail -1); HAVE=0
[ ! -d $LEAFD ] || HAVE=$(timeout 30 du -sxB1 $LEAFD 2>/dev/null | cut -f1)
[ -e $LEAFD/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || [ $((FREE + ${HAVE:-0})) -ge 399431958528 ] || { echo "the Sulphur 3 transformer leaf is not built and /home has $((FREE >> 30)) GiB free (leaf so far $((${HAVE:-0} >> 30)) GiB), under the 372 GiB a new weight leaf needs: no submit"; exit 75; }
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
