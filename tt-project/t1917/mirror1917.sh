#!/bin/bash
# task 1917: keep a copy of a CPU run's saved state (block checkpoint, forward files, logs) on the project host, so a
# host that goes down costs a restart from the last saved block on another box, not the run (update 6111, step 5).
# mirror1917.sh <alias> <remote OUT folder> <local folder> [<seconds between pulls, default 600>] [<hours, default 14>]
# It only reads the remote folder. It ends when forward03.pt (the 4th forward) is here, or after the hours.
set -u
H=${1:?alias}; R=${2:?remote OUT folder}; L=${3:?local folder}; EVERY=${4:-600}; HOURS=${5:-14}
END=$(( $(date +%s) + HOURS * 3600 ))
mkdir -p "$L"
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
while [ "$(date +%s)" -lt "$END" ]; do
  if timeout 1500 ttp copy -- rsync -a --partial --chmod=u+rw --include 'block-ckpt.pt' --include 'forward*.pt' \
      --include 'progress.jsonl' --include 'run.log' --include 'start.json' --include 'status.txt' --exclude '*' \
      "$H:$R/" "$L/"; then
    echo "$(now) pulled from $H: $(cd "$L" && ls -l --time-style=+%H:%M:%SZ block-ckpt.pt forward*.pt 2>/dev/null | awk '{print $7 " " $5 " " $6}' | tr '\n' ';') $(tail -n 1 "$L/status.txt" 2>/dev/null)"
  else
    echo "$(now) pull from $H failed (code $?): the last good copy stays in $L"
  fi
  [ -e "$L/forward03.pt" ] && { echo "$(now) forward 4 is here: done"; exit 0; }
  sleep "$EVERY"
done
echo "$(now) the hours are over"
