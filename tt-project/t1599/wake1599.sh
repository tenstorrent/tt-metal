#!/bin/bash
# t1599: the retry_when probe of the wait on sulphur's answer to note d65a4004a705ef5f (questions a-e on the f302 lane).
# Exit 0 (a run wakes): sulphur replied naming the note or the re-ask, or the note has been filed for 30 minutes with no
# reply and the one re-ask the spec allows is not sent yet. Exit 1 with one fixed line otherwise. It sends nothing and
# touches no box; its only write is its own state file (when it first saw the note filed).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 1
N=d65a4004a705ef5f; D=/home/smarton/fasth3/data/t1599; TTP=tt-project/harness/bin/ttp
mkdir -p $D
if $TTP ack-wait probe --from sulphur --hash $N > /dev/null 2>&1; then echo "sulphur answered note $N"; exit 0; fi
if [ -s $D/reask.id ]; then   # the id of the re-ask, written by the run that sent it
  R=$(head -n 1 $D/reask.id | tr -cd 'a-f0-9')
  if [ -n "$R" ] && $TTP ack-wait probe --from sulphur --hash "$R" > /dev/null 2>&1; then echo "sulphur answered the re-ask $R"; exit 0; fi
else
  case $($TTP note --status $N 2> /dev/null | head -n 1) in
  filed-local:*|waiting:*|delivered:*|"sent back:"*)
    [ -s $D/filed.epoch ] || date +%s > $D/filed.epoch
    F=$(tr -cd 0-9 < $D/filed.epoch)
    if [ $(($(date +%s) - ${F:-0})) -ge 1800 ]; then echo "note $N: filed 30 minutes ago and no answer, the one re-ask is due"; exit 0; fi ;;
  esac
fi
echo "f302 lane: waits on sulphur's answer to note $N"
exit 1
