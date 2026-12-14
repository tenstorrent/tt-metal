#!/bin/bash
# launch1792.sh: once prep1792 has ended well, stage the kit, send it to yyz2-c21u08 and start the text render there.
# One detached driver (worker-waits.md): each step logs its exit code; the first non-zero one goes to the marker.
# Launch: ttp detach launch1792 --step none --idle-ok "waits on prep and on the box's venv build" -- bash tt-project/t1792/launch1792.sh <run dir>
set -eo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; RUN=${1:?run dir}; TTP=$R/tt-project/harness/bin/ttp
M=/home/smarton/fasth3/data/flash-authors-ref/launch1792.marker
trap 'echo $? > "$M"' EXIT
say() { echo "[launch1792 $(date '+%F %T %Z')] $*"; }
step() { local n=$1; shift; local rc=0; "$@" || rc=$?; say "step $n: rc $rc"; return $rc; }
# prep: at most 20 minutes more
for i in $(seq 1 240); do [ -e "$RUN/prep1792.rc" ] && break; sleep 5; done
[ "$(cat "$RUN/prep1792.rc" 2>/dev/null)" = 0 ] || { say "STOP: prep1792 rc $(cat "$RUN/prep1792.rc" 2>/dev/null || echo none)"; exit 3; }
grep -q 'ex4\|first.png' /home/smarton/fasth3/data/flash-authors-ref/text-fl-s42/text-state.json || say "note: text-state.json of fl names no picture path"
step stage bash "$X/send1792.sh" stage
step send "$TTP" lock --cpu yyz2-c21u08 -- bash "$X/send1792.sh" send
step start "$TTP" lock --cpu yyz2-c21u08 -- bash "$X/send1792.sh" start text
"$TTP" progress report result --key launch-text "text render started on yyz2-c21u08 (authors' code, fp32, CPUs 8-31)" || true
say "LAUNCH-DONE"
