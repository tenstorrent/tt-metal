#!/bin/bash
# probe1448.sh [chain name]: wait probe of task 1448 (read-only, run from the project root by the harness).
# Exit 0 once the chain (default 'split', blx04 job 634) and its read step (post1448.sh) have ended, 1 until then.
c=${1:-split}
if [ -e "/home/smarton/fasth3/tt-metal/tt-project/t1448/seq-$c.done" ]; then
    echo "1448: chain $c and its read step ended"
    exit 0
fi
echo "1448: waiting for chain $c on the blx04 broker and its read step"
exit 1
