#!/bin/bash
# probe1488e.sh <10s|15s>: exit 0 once chain1488e.sh's gate wrote its verdict for that cell's land head
# (/home/smarton/fasth3/data/t1488/land/tested-<st>.sha or .diff) or the chain ended; 1 while the job is owed.
S=/home/smarton/fasth3/data/t1488/land; D=$(cd "$(dirname "$0")" && pwd); st=${1:?10s or 15s}
if [ -s $S/tested-$st.sha ]; then echo "t1488: the $st land head $(cut -c1-12 $S/tested-$st.sha) is device-tested, byte-identical with the first tested head's clips"; exit 0; fi
if [ -s $S/tested-$st.diff ]; then echo "t1488: the $st land head's job did not carry over: $(head -1 $S/tested-$st.diff | cut -c1-200)"; exit 0; fi
if [ -s $D/chain1488e.done ]; then echo "t1488: chain1488e ended (rc $(cat $D/chain1488e.done)) with no verdict for the $st land head"; exit 0; fi
echo "t1488: waits on the blx04 job of the $st land head (chain1488e)"; exit 1
