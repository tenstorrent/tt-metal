#!/bin/bash
# wake1526.sh (no arguments): task 1526's retry_when after run 5857. Read-only, model-free, under a second.
# Exit 0 (wake the task) once chain1526c.sh has ended AND one of: it failed, its byte table is not 11 of 11 SAME
# (something to judge), or the VBench watcher vbwait1526.sh has ended. Else one constant line and exit 1.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5857
B=/home/smarton/fasth3/data/t1526/BYTES-c.txt
if [ -e $R/chain1526c.rc ]; then
    if ! grep -qx 0 $R/chain1526c.rc; then echo "t1526: chain1526c ended with $(head -c 20 $R/chain1526c.rc)"; exit 0; fi
    if ! grep -q '^BYTES TOTAL: 11 of 11 SAME' $B 2>/dev/null; then echo "t1526: chain1526c ended, BYTES-c is not 11 of 11 SAME"; exit 0; fi
    if [ -e $R/vbwait1526.rc ]; then echo "t1526: chain1526c and the VBench watcher ended"; exit 0; fi
fi
echo "t1526 waits on chain1526c (blx04 broker) and on the VBench scores (a scoring route)"
exit 1
