#!/bin/bash
# t1599, blx04 side: the proof batch on f302 as one detached chain, users first at every step.
# For each tag in turn: wait until `send1599.sh check` reads GO (the idle check sulphur named, ttp occupancy, and the
# broker shows no job but the serving worker), submit one preemptable job (budget 570 s), wait until it has left the
# broker, read its RESULT. DONE ends the chain; STOPPED sends the next tag in the next idle window; FAILED ends it.
# At the end it reads whether the serving worker has the box back and makes the proof rows. It never submits while the
# check is busy, never more than one job at a time, and stops asking for a window after CHAIN_MAX_S (3 h).
# Run: ttp detach --idle-ok "waits on the f302 broker and its idle window" --step none chain1599 -- tt-project/t1599/chain1599.sh 2 4
# State is on the box (jobs/<tag>/RESULT) and in send/sent.log: a second run with the same tags adopts what is there.
# Exit: 0 DONE; 3 the tags ran out while jobs kept stopping; 5 a sent job left no RESULT; 6 submit refused; 7 FAILED; 75 no window.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; S=$P/t1599/send1599.sh; BOX=om-f3-gbh02; T=/mnt/sulphur/fasth3
D=/home/smarton/fasth3/data/t1599; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
FIRST=${1:?first tag number}; LAST=${2:?last tag number}; LABEL=${3:-flashon-f302}; MORE=${4:-build.env}
END=$(($(date +%s) + ${CHAIN_MAX_S:-10800}))
say() { echo "chain1599 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
result() { $P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX "cat $T/jobs/$1/RESULT 2> /dev/null" 2> /dev/null | head -n 1 | cut -c1-300; }
gone() {  # returns once no job of ours is in the broker
  while :; do
    $S wait > /dev/null 2>&1 && return 0
    [ "$(date +%s)" -lt $((END + 900)) ] || { say "a job is still in the broker past the time cap"; return 1; }
    sleep 20
  done
}
fin() {  # the worker's return (read for up to 8 min), the rows when a clip is there, then the exit code
  gone || exit 4
  for i in $(seq 1 16); do A=$($S after 2>&1 | tail -n 1 | cut -c1-240); case $A in WORKER_BACK*) break ;; esac; sleep 30; done
  say "after: $A"
  [ "$1" = 0 ] && say "rows: $($S rows $LABEL 2>&1 | tail -n 1 | cut -c1-240)"
  say "CHAIN_END rc $1"
  exit "$1"
}
n=$FIRST; lastv=
while [ $n -le $LAST ]; do
  tag=p$n
  gone || exit 4
  R=$(result $tag)
  if [ -z "$R" ]; then
    if grep -q " submit $tag $LABEL rc=0" $D/send/sent.log 2> /dev/null; then say "$tag was sent and left no RESULT"; fin 5; fi
    while :; do
      V=$($S check 2>&1 | tail -n 1 | cut -c1-200)
      case $V in GO*) break ;; esac
      [ "$V" = "$lastv" ] || { say "no window: $V"; lastv=$V; }
      [ "$(date +%s)" -lt $END ] || { say "NO_WINDOW within the time cap"; fin 75; }
      sleep 45
    done
    say "window: $V"; lastv=
    O=$($S submit $tag 570 $LABEL $MORE 2>&1); r=$?
    say "$(printf '%s\n' "$O" | tail -n 1 | cut -c1-240)"
    if [ $r = 75 ]; then say "submit $tag refused as busy (a user came between check and submit): waiting for the next window"; sleep 45; continue; fi
    [ $r = 0 ] || { say "submit $tag rc $r"; fin 6; }
    sleep 20
    continue   # the same tag again: wait until it has left the broker, then read its RESULT
  fi
  say "$tag: $R"
  case $R in
  DONE*) fin 0 ;;
  STOPPED*) n=$((n + 1)) ;;
  *) fin 7 ;;
  esac
done
say "tags p$FIRST..p$LAST are used up and no job read DONE"
fin 3
