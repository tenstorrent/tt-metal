#!/bin/bash
# beat1841.sh N EPOCH (task 1841): wake probe. Exit 0 once arm A has row N (probe1841.sh c N: also when its job has
# ended or is gone), or once the clock passes EPOCH (the progress line of o893 and o900, due every 2 h). Else 1.
D=$(cd "$(dirname "$0")" && pwd)
# N = next: the forward after the last one pass1841.sh has noted (7, the DONE row, once all six are noted).
[ "$(date +%s)" -ge "${2:?epoch}" ] && { echo "t1841: the progress line is due"; exit 0; }
N=${1:?row}; W=/home/smarton/fasth3/data/flash-voice-authors/snd-early
[ "$N" = next ] && { N=4; for k in 4 5 6; do [ -e $W/pass-$k.noted ] && N=$((k + 1)); done; }
exec bash $D/probe1841.sh c "$N"
