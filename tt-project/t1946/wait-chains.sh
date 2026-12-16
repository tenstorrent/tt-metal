#!/bin/bash
# exits 0 once chain-c's rc exists (both remaining blx04 jobs ended)
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7799
if [ -e $R/t1946-chain-c.rc ]; then echo "t1946 chains ended"; exit 0; fi
echo "t1946 waiting: chain-b2 job 974 (o-1213) then chain-c (s-served)"; exit 1
