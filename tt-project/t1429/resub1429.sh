#!/bin/bash
# resub1429.sh: task #1429's detached driver for the coordinator's update of 09:40 PST 12-07. It runs the chains of
# resub.queue one after another (so at most one job of this task is in the broker's line), each through chain1429.sh
# unchanged; blx04-submit.sh holds every submit behind the flash gate (flashwait.sh gate). When a flash job joins the
# line while this task's job still waits there, that job is withdrawn with the broker's own cancel (a queued job only,
# never a running one): chain1429.sh counts it as no try and submits again once the gate opens. After each chain its
# CPU post steps run in the background, one chain at a time, and write post/alldone-<chain>.
# Queue line: chain|label|plan|optional plan or -|max jobs|crisp groups or -|bg groups or -      (# starts a comment)
# The queue is read again before each chain, so lines may be added while it runs; chains in resub.done are skipped.
set -o pipefail
T=/home/smarton/fasth3/tt-metal; D=$T/tt-project/t1429; R=/home/smarton/fasth3/data/t1429/post
TTP=$T/tt-project/harness/bin/ttp; Q=$D/resub.queue; DONE=$D/resub.done; LOG=$D/resub.log
cd "$T" || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$(now) $*" | tee -a "$LOG"; }
jstat() { timeout 10 tt-device-mcp status -j "$1" 2>/dev/null | awk '/^Status:/ { print $2; exit }'; }
lastid() { tail -n 1 "$D/$1.state" 2>/dev/null | awk -F'\t' '$2 == "job" { print $3 }'; }
post() {  # the CPU post steps of one chain
  ( flock 9
    bash "$D/after1429.sh" "$1"
    [ "$2" = - ] || bash "$D/crisp1429.sh" $2
    [ "$3" = - ] || bash "$D/bg1429.sh" $3
    : > "$R/alldone-$1"
    "$TTP" progress report result --key "post-$1" "post steps of chain $1 ended $(now): $R/TABLE.txt"
  ) 9> "$D/resub.post.lock" >> "$D/resub.post-$1.log" 2>&1 &
}
while :; do
  line=$(grep -v -e '^#' -e '^$' "$Q" 2>/dev/null | while IFS='|' read -r n rest; do
           grep -qxF "$n" "$DONE" 2>/dev/null || { echo "$n|$rest"; break; }; done)
  [ -n "$line" ] || break
  IFS='|' read -r N LABEL PLAN OPT MAX CRISP BG <<< "$line"
  seen=$(lastid "$N"); beat=$(date +%s)
  say "chain $N starts (label $LABEL, at most ${MAX:-1} job)"
  bash "$D/chain1429.sh" "$N" "$LABEL" "$PLAN" "${OPT:--}" "${MAX:-1}" >> "$D/resub-$N.out" 2>&1 &
  cpid=$!
  while kill -0 $cpid 2>/dev/null; do
    sleep 45
    id=$(lastid "$N")
    if [ -n "$id" ] && [ "$id" != "$seen" ]; then
      seen=$id; beat=$(date +%s); say "chain $N: blx04 job $id is in the line"
      "$TTP" obligation progress o569 "task #1429: blx04 job $id (chain $N, plan $PLAN) entered the line $(now), behind the flash gate of the 09:40 PST update; rows so far: /home/smarton/fasth3/private/fast-hyperflow/ROWS-arms.txt PARTs 1-7" >> "$LOG" 2>&1 || true
    fi
    if [ $(( $(date +%s) - beat )) -ge 6000 ]; then
      beat=$(date +%s); f=$(bash "$D/flashwait.sh" rows 2>/dev/null | tail -n 1)
      "$TTP" obligation progress o569 "task #1429: chain $N still waits at $(now) (last job id ${id:-none}); $f; rows so far: /home/smarton/fasth3/private/fast-hyperflow/ROWS-arms.txt PARTs 1-7" >> "$LOG" 2>&1 || true
    fi
    [ -n "$id" ] || continue
    [ "$(jstat "$id")" = queued ] || continue
    bash "$D/flashwait.sh" waits >/dev/null || continue
    [ "$(jstat "$id")" = queued ] || continue
    timeout 20 tt-device-mcp kill "$id" >> "$LOG" 2>&1
    say "chain $N: job $id withdrawn from the line (a flash job waits); the chain submits again once the gate opens"
  done
  wait $cpid; rc=$?
  say "chain $N ended (rc $rc)"
  post "$N" "${CRISP:--}" "${BG:--}"
  echo "$N" >> "$DONE"
done
wait
say "queue done"
