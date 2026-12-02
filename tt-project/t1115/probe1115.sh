#!/bin/bash
# probe1115.sh [<chain's .rc file>]   retry_when of a wait on the chain: exit 0 once the chain ended (whatever the
# outcome) or its process is gone, 1 while it still waits on the blx04 broker. Read-only.
D=$(cd "$(dirname "$0")" && pwd); RC=${1:-}
if [ -e $D/chain1115.done ]; then echo "task 1115: the chain ended (exit $(cat $D/chain1115.done)): $(tail -1 $D/chain1115.results 2>/dev/null)"; exit 0; fi
if [ -n "$RC" ]; then
  rc=0; /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$RC" > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || { echo "task 1115: the chain's process is gone (check exit $rc)"; exit 0; }
fi
echo "task 1115: waiting on the blx04 broker: $(tail -1 $D/chain1115.results 2>/dev/null)"; exit 1
