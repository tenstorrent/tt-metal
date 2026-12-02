#!/usr/bin/env bash
# hal_docs_resume.sh <session-id>: wait for the HAL arm's queue to be idle (3 checks 20s apart), stop its agent,
# resume the same session with a note that the HAL design docs are now in $EXP/hal/docs.
set -uo pipefail
source "$(dirname "$0")/../env.sh"; need EXP
A=$EXP/hal; SID=$1
busy() { local n=0; for s in pending compiling compiled running; do n=$((n + $(ls $A/queue/$s/*.json 2>/dev/null | wc -l))); done; echo $n; }
idle=0
while (( idle < 3 )); do
  if [[ $(busy) == 0 ]]; then idle=$((idle+1)); else idle=0; fi
  sleep 20
done
pids=$(pgrep -f -- "^bwrap .*--bind $A $A") || { echo "no hal bwrap"; exit 1; }
echo "$(date -Is) stopping hal agent pids: $pids"
kill $pids; for i in $(seq 30); do pgrep -f -- "--bind $A $A" >/dev/null || break; sleep 1; done
date -Is > $A/docs_added_at
export MSG="Note from the experiment operator (not an error on your side): the HAL's design documentation is now available read-only as Markdown in $A/docs/ (start with README.md and overview.md; the MOP, replay, unpack, pack, sync and cfg pages are the most relevant to your work). It explains how each hal:: interface is meant to be used. The code in tt_llk_blackhole is the source of truth if the two ever disagree. Your session was stopped briefly to deliver this; any shell loops you were running were killed, but queue jobs that finished have their results. Check what finished and continue the task under the same rules."
exec $HALX_DIR/run/resume.sh hal $SID
