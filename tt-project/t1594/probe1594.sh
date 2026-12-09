#!/bin/bash
# FastH3 task 1594: the wait of its hand-off. Exit 0 once the chain has ended (any outcome) or its reminder to Quad
# could not be sent; 1 while not.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6024
if [ -e $R/chain1594e.rc ]; then echo "t1594: chain1594e ended, rc $(cat $R/chain1594e.rc)"; exit 0; fi
if grep -aq 'reminder to Quad: rc=[1-9]' $R/chain1594e.log 2> /dev/null; then echo "t1594: the chain's reminder to Quad was not sent"; exit 0; fi
echo "t1594: waiting for chain1594e (32 answering chips, then cache leaves and the proof clip on yyz2-d26u08)"; exit 1
