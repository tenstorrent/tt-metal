#!/bin/bash
# Task 1722 wake probe (read only): 0 once the cut arm's rows are in, the pair chain has ended, or 20:50 PST 12-12 has passed
# (then a run looks at the box again); 1 while the blx04 jobs still wait.
Q=/home/smarton/fasth3/data/t1722
if [ -e $Q/out/pair1/cut/done ] || [ -e $Q/chain-pair.done ]; then echo "t1722: pair rows are in"; exit 0; fi
if [ "$(date +%s)" -ge 1797137400 ]; then echo "t1722: 20:50 PST passed with no cut-arm rows"; exit 0; fi
echo "t1722: waiting for the blx04 jobs (split, base, cut)"; exit 1
