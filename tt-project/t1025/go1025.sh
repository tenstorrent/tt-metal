#!/bin/bash
# t1025: the drink-can request (sulphur bench case ex2, seeds 4243 4249 4255 4261) on a t2va pipeline with the 0.25
# fuse (v1tm025), dense against the default, one 600 s preemptable blx04 broker job a unit, one at a time (never more
# than 600 s: user msg #945). Waits while a window of sulphur's, a live stream or the disk check holds blx04, then runs
# chain1025.sh r <commit> <label>... (units: land-<label>.plan; clips to /home/smarton/fasth3/data/t1025/out-land-<sha12>).
# Launch: ttp detach go1025 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1025/go1025.sh <commit> <label>...
# Exit: the chain's end marker chain1025r.done (0: every unit ended 0). 6: blx04 was held for 6 h, nothing submitted.
set -uo pipefail
SHA=${1:?commit}; shift
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1025; H=$P/harness/bin; X=/home/smarton/fasth3/data/t1025
say() { echo "[$(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z')] $*"; }
window() { $H/fasth3-blx04-users-first > /dev/null 2>&1; [ $? = 75 ]; }
n=0; while window || ! ttp occupancy blx04 --step test > /dev/null 2>&1 || ! $H/fasth3-blx04-disk > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 360 ] || { say "a window, a live stream or the disk check held blx04 for 6 h: nothing submitted"; exit 6; }
  sleep 60
done
FILE=$(bash $P/t997/where025.sh v1tm025) || { say "no whole v1tm025.safetensors on this box"; exit 3; }
say "no window open, box free: chain1025r starts on $FILE: $*"
T1025_RESUME7=1 T1025_FILE=$FILE T1025_OUT=$X bash $D/chain1025.sh r $SHA "$@"
rc=$(cat $D/chain1025r.done 2> /dev/null || echo 9)
say "chain ended, rc $rc"; exit $rc
