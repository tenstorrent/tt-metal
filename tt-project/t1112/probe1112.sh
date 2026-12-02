#!/bin/bash
# probe1112.sh <label> [<chain's .rc file>]   retry_when of a wait on the chain: exit 0 once the label's export ended
# or the chain ended (whatever the outcome), 1 while it still waits. Read-only.
D=$(cd "$(dirname "$0")" && pwd); L=${1:?label}; RC=${2:-}
if [ -e $D/post-$L.done ]; then echo "task 1112: the export of $L ended (exit $(cat $D/post-$L.done))"; exit 0; fi
if [ -e $D/chain1112.done ]; then echo "task 1112: the chain ended (exit $(cat $D/chain1112.done)) before an export of $L"; exit 0; fi
if [ -n "$RC" ]; then
  rc=0; /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$RC" > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || { echo "task 1112: the chain's process is gone (check exit $rc) with no export of $L"; exit 0; }
fi
echo "task 1112: waiting on the blx04 broker job of $L and its export"; exit 1
