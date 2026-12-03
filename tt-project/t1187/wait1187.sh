#!/bin/bash
# wait1187.sh: the wait of task #1187 as one detached job, so the hand-off's retry_when is a plain
# `ttp detach --check <rc>` (the daemon re-defers such a wait model-free while this log advances).
# Runs probe1187.sh once a minute and prints its line; exits 0 once the probe does. Read-only; no device.
D=/home/smarton/fasth3/tt-metal/tt-project/t1187
while :; do
  out=$(bash $D/probe1187.sh "$@"); rc=$?
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $out"
  [ $rc = 0 ] && exit 0
  [ $rc = 1 ] || exit $rc
  sleep 60
done
