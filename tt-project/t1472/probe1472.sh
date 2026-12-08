#!/bin/bash
# probe1472.sh [chain name]: wait probe of task 1472 (read-only, run from the project root by the harness).
# Exit 0 once the chain (default 'stream') and its sequence script (seq1472.sh) have ended, 1 until then.
# probe1472.sh detached <rc file>...: exit 0 once those detached CPU jobs of ours ended (clean or not: the line says which),
# 1 while one runs.
c=${1:-stream}
if [ "$c" = detached ]; then
    /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "${@:2}" > /dev/null 2>&1
    rc=$?
    case $rc in
        0) echo "1472: detached job ended clean"; exit 0 ;;
        4) echo "1472: detached job ended with a failure or is gone"; exit 0 ;;
    esac
    echo "1472: waiting for the detached CPU job"
    exit 1
fi
if [ -e "/home/smarton/fasth3/tt-metal/tt-project/t1472/seq-$c.done" ]; then
    echo "1472: chain $c and its read step ended"
    exit 0
fi
# The chain's own detached run (run 5392) ended or is gone without the marker (a reboot, a kill): wake as well.
r=${T1472_CHAIN_RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/5392/chain1472.rc}
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$r" > /dev/null 2>&1
case $? in
    0|4) echo "1472: chain $c ended without its marker (detached run ended or gone)"; exit 0 ;;
esac
echo "1472: waiting for chain $c on the blx04 broker and its read step"
exit 1
