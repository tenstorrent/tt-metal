#!/bin/bash
# t1039 hand-off probe (read-only, run in the project root): exit 0 once the chain has ended the label asked for
# (a label: that label's jobs; all: the whole chain), 1 while it still runs. A chain that ended or died early
# passes too (ttp detach --check on its rc file), so the wake reads why.
#   wait1039.sh [label|all] [chain name] [run folder of the detach]
D=$(cd "$(dirname "$0")" && pwd); W=${1:-all}; N=${2:-chain1039}
RC=${3:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/3771}/$N.rc
last=$(tail -1 $D/$N.results 2>/dev/null | cut -c1-200)
if [ -e $D/$N.done ]; then echo "t1039 chain $N ended (exit $(cat $D/$N.done)): $last"; exit 0; fi
if [ "$W" != all ] && grep -qs "^$W " $D/$N.labels; then echo "t1039 $W jobs ended: $last"; exit 0; fi
if /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $RC > /dev/null 2>&1; then
  echo "t1039 chain process $N ended without its done file: $last"; exit 0; fi
echo "t1039 waits on the blx04 broker jobs of $N ($W): ${last:-no job has ended yet}"; exit 1
