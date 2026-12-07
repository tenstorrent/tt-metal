#!/bin/bash
# probe1448.sh [chain name]: wait probe of task 1448 (read-only, run from the project root by the harness).
# Exit 0 once the chain (default 'split', blx04 job 634) and its read step (post1448.sh) have ended, 1 until then.
# probe1448.sh detached <rc file>: exit 0 once that detached CPU job of ours ended (clean or not: the line says which),
# 1 while it runs.
c=${1:-split}
if [ "$c" = detached ]; then
    /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "${2:?rc file}" > /dev/null 2>&1
    rc=$?
    case $rc in
        0) echo "1448: detached job ended clean"; exit 0 ;;
        4) echo "1448: detached job ended with a failure or is gone"; exit 0 ;;
    esac
    echo "1448: waiting for the detached CPU job"
    exit 1
fi
if [ -e "/home/smarton/fasth3/tt-metal/tt-project/t1448/seq-$c.done" ]; then
    echo "1448: chain $c and its read step ended"
    exit 0
fi
echo "1448: waiting for chain $c on the blx04 broker and its read step"
exit 1
