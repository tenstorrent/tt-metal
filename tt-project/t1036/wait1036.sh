#!/bin/bash
# t1036 hand-off probe (read-only, run in the project root): exit 0 once the chain has ended the label asked for
# (served: the served-math jobs; all: the whole chain), 1 while it still runs. A chain that ended or died early
# passes too (ttp detach --check on its rc file), so the wake reads why.
#   wait1036.sh [served|all]
D=$(cd "$(dirname "$0")" && pwd); W=${1:-all}
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3751/chain1036.rc
last=$(tail -1 $D/chain1036.results 2>/dev/null | cut -c1-200)
if [ -e $D/chain1036.done ]; then echo "t1036 chain ended (exit $(cat $D/chain1036.done)): $last"; exit 0; fi
if [ "$W" = served ] && grep -qs '^served' $D/chain1036.labels; then echo "t1036 served jobs ended: $last"; exit 0; fi
if /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $RC > /dev/null 2>&1; then
  echo "t1036 chain process ended without its done file: $last"; exit 0; fi
echo "t1036 waits on the blx04 broker jobs of chain1036 ($W): ${last:-no job has ended yet}"; exit 1
