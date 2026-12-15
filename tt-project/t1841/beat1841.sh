#!/bin/bash
# beat1841.sh N EPOCH (task 1841): wake probe. Exit 0 once arm A has row N (probe1841.sh c N: also when its job has
# ended or is gone), or once the clock passes EPOCH (the progress line of o893 and o900, due every 2 h). Else 1.
D=$(cd "$(dirname "$0")" && pwd)
# N = next: the forward after the last one pass1841.sh has noted (7, the DONE row, once all six are noted); its
# not-yet line is the same every time (a changed line would wake a run).
# EPOCH = due: 115 min after the last progress line (snd-early/progress.stamp, touched by pass1841.sh).
# HARD (optional third word): an epoch at which it passes whatever the state (pass1841.sh then exits 11: the wake).
W=/home/smarton/fasth3/data/flash-voice-authors/snd-early; E=${2:?epoch}; now=$(date +%s)
[ "$E" = due ] && E=$(( $(stat -c %Y $W/progress.stamp 2> /dev/null || echo 0) + 6900 ))
[ -n "${3:-}" ] && [ "$now" -ge "$3" ] && { echo "t1841: the task's wake time has come"; exit 0; }
[ "$now" -ge "$E" ] && { echo "t1841: the progress line is due"; exit 0; }
N=${1:?row}
[ "$N" = next ] || exec bash $D/probe1841.sh c "$N"
N=4; for k in 4 5 6; do [ -e $W/pass-$k.noted ] && N=$((k + 1)); done
out=$(bash $D/probe1841.sh c "$N"); rc=$?
[ $rc = 1 ] && { echo "t1841: arm A has no new row yet"; exit 1; }
echo "$out"; exit $rc
