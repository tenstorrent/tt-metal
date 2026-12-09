#!/bin/bash
# t1598, blx04 side: the proof batch on f202 as one detached chain, users first at every step (modelled on t1599's).
# For each tag in turn: wait until `submit1598.sh check` reads GO (no hold of sulphur's on file, its idle signal exits 0,
# the broker shows no job but the serving worker), submit one preemptable job (budget 570 s, never more), wait until it
# has left the broker, read its RESULT. DONE ends the chain; STOPPED, YIELDED and TERMED send the next tag in the next
# idle window; anything else ends it. At the end it reads whether the serving worker has the box back and makes the
# proof rows. It never submits while the check is busy, never more than one job at a time, and stops asking for a
# window after CHAIN_MAX_S (3 h).
# Run: ttp detach --idle-ok "waits on the f202 broker and its idle window" --step none chain1598 -- tt-project/t1598/chain1598.sh 1 5
# State is on the box (jobs/<tag>/RESULT, submit.state): a second run with the same tags adopts what is there.
# Exit: 0 DONE; 3 the tags ran out while jobs kept stopping; 4 a job stayed in the broker past the cap; 5 a sent job
# left no RESULT; 6 submit refused; 7 FAILED, KILLED or NOTSTARTED; 75 no window.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; S=$P/t1598/submit1598.sh; C=$P/t1598/collect1598.sh
. $P/t1598/lane1598.env
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
FIRST=${1:?first tag number}; LAST=${2:?last tag number}; LABEL=${3:-flashon-f202}
PLAN=${4:-wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44}; MORE=${5:-}   # no build file: a job on f202 never converts weights (leaves1598.sh brings the leaves)
END=$(($(date +%s) + ${CHAIN_MAX_S:-10800}))
say() { echo "chain1598 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
result() { $P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX "cat $T/jobs/$1/RESULT 2> /dev/null" 2> /dev/null | head -n 1 | cut -c1-300; }
sent() { $P/harness/bin/ttp lock --shared $BOX -- $SSH $BOX "test -d $T/jobs/$1 && echo SENT" 2> /dev/null | grep -q '^SENT$'; }
gone() {  # returns once no job of ours is in the broker; an unreadable status is not "gone"
  local l st
  while :; do
    l=$($S status 2>&1 | grep -m 1 -E '^(job [0-9]+ tag |no job of this lane yet)')
    case $l in
    "no job"*) return 0 ;;
    job*)
      st=$(printf '%s\n' "$l" | sed -n 's/.*Status: *\([A-Za-z_-]*\).*/\1/p' | tr A-Z a-z)
      case $st in ''|running|queued|pending|preempting|waiting|starting) ;; *) return 0 ;; esac ;;
    esac
    [ "$(date +%s)" -lt $((END + 900)) ] || { say "a job is still in the broker past the time cap: ${l:-status unreadable}"; return 1; }
    sleep 20
  done
}
fin() {  # the worker's return (read for up to 8 min), the rows when a clip is there, then the exit code
  local a i
  gone || exit 4
  for i in $(seq 1 16); do
    a=$($S status 2>&1 | grep -m 1 '^box: ' | cut -c1-240)
    case $a in *"runs "*ltx-host*) a="WORKER_BACK $a"; break ;; esac
    sleep 30
  done
  say "after: ${a:-the box row is unreadable}"
  say "status: $($S status 2>&1 | tr '\n' '|' | cut -c1-600)"
  [ "$1" = 0 ] && say "rows: $($C rows $LABEL 2>&1 | tail -n 1 | cut -c1-240)"
  say "CHAIN_END rc $1"
  exit "$1"
}
n=$FIRST; lastv=
while [ $n -le $LAST ]; do
  tag=p$n
  gone || exit 4
  R=$(result $tag)
  if [ -z "$R" ]; then
    if sent $tag; then say "$tag was sent and left no RESULT"; fin 5; fi
    while :; do
      V=$($S check 2>&1 | tail -n 1 | cut -c1-200)
      case $V in GO*) break ;; esac
      [ "$V" = "$lastv" ] || { say "no window: $V"; lastv=$V; }
      [ "$(date +%s)" -lt $END ] || { say "NO_WINDOW within the time cap"; fin 75; }
      sleep 45
    done
    say "window: $V"; lastv=
    O=$($S submit $tag 570 $LABEL $PLAN $MORE 2>&1); r=$?
    say "$(printf '%s\n' "$O" | grep -m 1 -E '^(SUBMITTED|WITHDRAWN|BUSY)' | cut -c1-240)"
    say "$(printf '%s\n' "$O" | tail -n 1 | cut -c1-240)"
    if [ $r = 75 ]; then
      # refused or withdrawn as busy (a user came between check and submit); a withdrawn tag is used up
      if sent $tag; then say "submit $tag was withdrawn: the next tag at the next window"; n=$((n + 1)); else say "submit $tag refused as busy: waiting for the next window"; fi
      sleep 45; continue
    fi
    [ $r = 0 ] || { say "submit $tag rc $r"; fin 6; }
    sleep 20
    continue   # the same tag again: wait until it has left the broker, then read its RESULT
  fi
  say "$tag: $R"
  case $R in
  DONE*) fin 0 ;;
  STOPPED*|YIELDED*|TERMED*) n=$((n + 1)) ;;
  *) fin 7 ;;
  esac
done
say "tags p$FIRST..p$LAST are used up and no job read DONE"
fin 3
