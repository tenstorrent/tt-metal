#!/bin/bash
# probeF1739.sh: exit 0 once the Flash chain of task 1739 (flashc1739.sh, which waits for chain1739) has ended
D=/home/smarton/fasth3/data/t1739; RD=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6917
if [ -e $D/chainF/DONE ] || [ -e $D/chainF/STOPPED ] || [ -e $RD/flashc1739.rc ]; then echo "task 1739: the Flash chain has ended"; exit 0; fi
echo "task 1739: the chains on yyz2-c21u08 still run"; exit 1
