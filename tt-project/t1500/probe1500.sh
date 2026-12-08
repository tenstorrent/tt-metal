#!/bin/sh
# Task 1500: model-free wait probe for its one blx04 job (broker job 075, chain c1).
# Exit 0 once the job has ended (whatever its outcome), 1 while it waits or runs. Read-only.
D=/home/smarton/fasth3/tt-metal/tt-project/t1500
[ -e "$D/c1.done" ] && { echo "task 1500: chain c1 done"; exit 0; }
s=$(timeout 20 tt-device-mcp status -j 075 2>/dev/null | grep -m1 '^Status:')
case "$s" in
  *queued*|*running*|"") echo "task 1500: waits on blx04 broker job 075"; exit 1 ;;
  *) echo "task 1500: broker job 075 ended"; exit 0 ;;
esac
