#!/bin/bash
# beat1841.sh N EPOCH (task 1841): wake probe. Exit 0 once arm A has row N (probe1841.sh c N: also when its job has
# ended or is gone), or once the clock passes EPOCH (the progress line of o893 and o900, due every 2 h). Else 1.
D=$(cd "$(dirname "$0")" && pwd)
[ "$(date +%s)" -ge "${2:?epoch}" ] && { echo "t1841: the progress line is due"; exit 0; }
exec bash $D/probe1841.sh c "${1:?row}"
