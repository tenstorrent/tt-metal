#!/bin/bash
# t890 copy of t880/blx04-submit.sh (preemptable jobs). Submit one spec
# (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself.
# Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes,
# while a live stream holds the box, while a t890 job is running or queued there or two FastH3 jobs wait, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
# run880.sh ends every job itself before 600 s; the driver resumes from results.jsonl after a preempt.
[ "$TO" -le 600 ] || { echo "TIMEOUT $TO over 600"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
Q=$(tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p')
if grep -q 'tt-project/t890/' <<<"$Q"; then echo "a t890 job is already running or queued on blx04"; exit 75; fi
# t890 is urgent (its answer was promised to the user for about 21:00 PST 11-27): its job may take its place in the
# queue behind a running FastH3 job and at most one waiting one, instead of racing the other chains for an empty queue
if [ "$(sed -n '/^QUEUED/,$p' <<<"$Q" | grep -c 'fasth3/')" -gt 1 ]; then
  echo "two or more FastH3 jobs already wait on blx04"; exit 75
fi
$R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
