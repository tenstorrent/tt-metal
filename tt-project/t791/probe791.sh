#!/bin/bash
# t791 wait probe (read-only): exit 0 once the blx04 chain <plan> and the exabox run have both ended, or the limit
# passed; 1 while not. Usage: probe791.sh <plan name> <limit epoch>
D=$(cd "$(dirname "$0")" && pwd); RUN=exa-ops-t791-1127T082411
[ "$(date +%s)" -lt "$2" ] || { echo "t791: the wait limit passed"; exit 0; }
[ -e $D/$1.done ] || { echo "t791: waiting on blx04 chain $1 (broker queue)"; exit 1; }
timeout 45 $D/../exabox/submit.sh status $RUN >/dev/null 2>&1 || { echo "t791: waiting on exabox run $RUN"; exit 1; }
echo "t791: blx04 chain $1 and exabox run $RUN ended"; exit 0
