#!/bin/bash
# t767 copy of t764/blx04-submit.sh, preemptable jobs. Submit one spec (blx03-runner format: ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on
# blx04 itself. Refuses while device work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health
# blx04 passes, while another FastH3 job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
# run767.sh ends every job itself before 600 s; the driver resumes from results.jsonl after a preempt.
[ "$TO" -le 600 ] || { echo "TIMEOUT $TO over 600"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
$R/bin/fasth3-box-health blx04
# Disk is checked here, before the submit, never inside the job: /home at most 93% used and 150 GB free, this task's data at most 20 GB.
DR=/home/smarton/fasth3/data/t767
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "/home at ${use}%: not submitting"; exit 75; }
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || { echo "/home ${free}G free: not submitting"; exit 75; }
gb=$(timeout 60 du -sxBG $DR 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "$DR ${gb}G: not submitting"; exit 75; }
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
# #764's chain goes first (coordinator, 2026-11-26): hold while its newest cell is pending or refused, at most 12 min
for i in $(seq 72); do
  hold=0
  for f in $P/t764/chain764*.state; do
    # only a live chain turns its cell into a job (chain764b died refused at 21:38 PST 11-26, #777 relaunches it)
    pgrep -f "t764/$(basename $f .state).sh" >/dev/null || continue
    case "$(tail -1 "$f" 2>/dev/null | cut -f2)" in pending|refused) hold=1;; esac
  done
  [ $hold = 1 ] || break; sleep 10
done
if tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/'; then
  echo "a FastH3 job is already running or queued on blx04"; exit 75
fi
$R/templates/device-lint.sh g15blx04 --workdir "$WD" --env "$ENV" --timeout "$TO" ${NEEDS:+--needs "$NEEDS"} "$TASK" $CMD
out=$(cd "$WD" && ttp lock blx04-device -- tt-device-mcp run-bg "$CMD" -w "$WD" -e "$ENV" -t "$TO" --preemptable 2>&1)
echo "$out"
id=$(echo "$out" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
[ -n "$id" ] || exit 1
echo "job=$id"
