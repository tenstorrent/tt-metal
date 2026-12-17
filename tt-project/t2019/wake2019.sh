#!/bin/bash
# Task 2019 wake check (model-free, read-only): exit 0 once the chain of run 8159 has ended (its rc file exists)
# or 18:45 PST 12-16 has passed (then the wake reads what is there); else 1 with one fixed line.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8159
if [ -s $R/t2019-chain.rc ]; then echo "t2019: the chain has ended (rc $(cat $R/t2019-chain.rc))"; exit 0; fi
if [ "$(date +%s)" -ge 1797475500 ]; then echo "t2019: 18:45 PST passed, the chain has not ended: read what is there"; exit 0; fi
echo "t2019: waiting for the chain t2019-chain (reads of arms B, C, C2, VBench device rows, box clean-up)"
exit 1
