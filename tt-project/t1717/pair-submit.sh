#!/bin/bash
# pair-submit.sh <route> <submit command...>: task 1717's cut-3 pair on the land head goes to ONE box, whichever of
# blx04 and f201 opens first, never to both (the coordinator's order of 19:08 PST 12-12). Both chains submit through
# this: a folder lock around the submit, and a marker ($M.sent: "<route> job <id> sent <time>") written when a submit
# gave a job id. A route whose marker is the other's sends nothing (exit 75, a refused try for chain_job). The f201
# chain removes its marker when its job ended without both arms' rows, so either box may take the next try.
set -uo pipefail
M=/home/smarton/fasth3/data/t1717/pair-c4; R=${1:?route}; shift
if ! mkdir $M.lock 2> /dev/null; then
  # a holder ended by SIGKILL leaves the folder behind: one older than 10 min is stale
  [ -z "$(find $M.lock -maxdepth 0 -mmin +10 2> /dev/null)" ] || rmdir $M.lock 2> /dev/null
  echo "pair-submit: the other route is submitting now: no submit on $R"; exit 75
fi
trap 'rmdir $M.lock 2> /dev/null' EXIT
if [ -s $M.sent ]; then
  read -r o rest < $M.sent
  [ "$o" = "$R" ] || { echo "pair-submit: the pair is on $o ($rest): no submit on $R"; exit 75; }
fi
out=$("$@" 2>&1); rc=$?
printf '%s\n' "$out"
id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -n 1)
[ -n "$id" ] || id=$(printf '%s\n' "$out" | grep -oE 'Job [0-9]+' | head -n 1 | tr -dc 0-9)
[ -z "$id" ] || echo "$R job $id sent $(TZ=America/Los_Angeles date '+%H:%M:%S PST')" > $M.sent
exit $rc
