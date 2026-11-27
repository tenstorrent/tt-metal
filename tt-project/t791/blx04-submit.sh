#!/bin/bash
# t791 copy of t767/blx04-submit.sh, preemptable jobs. Submit one spec (blx03-runner format:
# ID/TASK/TIMEOUT/WORKDIR/ENV/CMD/NEEDS) as a blx04 (g15blx04) broker job, run on blx04 itself. Refuses while device
# work is stopped (user #360: no state/user-backup-done), unless fasth3-box-health blx04 passes, while another FastH3
# job is running or queued there, or when device-lint refuses.
# Usage: blx04-submit.sh <spec>. Prints 'job=<id>' (chain_job reads it).
set -eo pipefail
S=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/harness
get() { sed -n "s/^$1=//p" "$S" | head -1; }
WD=$(get WORKDIR); ENV=$(get ENV); TO=$(get TIMEOUT); CMD=$(get CMD); NEEDS=$(get NEEDS); TASK=$(get TASK)
# run791.sh ends every job itself before 600 s; the drivers resume from their out folder after a preempt.
[ "$TO" -le 600 ] || { echo "TIMEOUT $TO over 600"; exit 2; }
[ -e $P/state/user-backup-done ] || { echo "device work stopped (user #360): no state/user-backup-done"; exit 75; }
[ ! -e /home/smarton/sulphur/ltx-server/tt-project/state/holds/msg5492-stream-proof ] || { echo "blx04: users first while the sulphur stream proof runs (messages 1042, 1057): no new FastH3 job while the sulphur hold file msg5492-stream-proof exists"; exit 75; }
[ "${TTP_NO_DEVICE:-0}" != 1 ] || { echo "TTP_NO_DEVICE=1: this task holds no device"; exit 75; }
$R/bin/fasth3-box-health blx04
ttp occupancy blx04 --step test >/dev/null || { echo "blx04 held by a live stream"; exit 75; }
# The attention chains (#764, #767, #768) go first (coordinator, 2026-11-26): hold while the newest cell of one of
# them is pending or refused, at most 12 min. Live = its state file changed in the last 7 min (a refused submit is
# retried every 5 min); a dead chain submits nothing. A chain that leaves the box without a FastH3 job for 20 s is
# asleep between its retries, not taking the gap: stop holding then (#772's chain takes the gap after 45 s).
idle=0
for i in $(seq 72); do
  hold=0; now=$(date +%s)
  for f in $P/t764/*.state $P/t767/*.state $P/t768/*.state; do
    [ -e "$f" ] || continue
    [ $((now - $(stat -c %Y "$f"))) -le 420 ] || continue
    case "$(tail -1 "$f" 2>/dev/null | cut -f2)" in pending|refused) hold=1;; esac
  done
  [ $hold = 1 ] || break
  if tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/'; then idle=0; else idle=$((idle + 1)); fi
  [ $idle -lt 3 ] || break
  sleep 10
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
