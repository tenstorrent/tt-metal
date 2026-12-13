#!/bin/bash
# task 1783: stage the tree, then job 1 (served file: B, A, C) and job 2 (card file: D0, D1, D2, D3), one lock hold each
cd "$(dirname "$0")/../.." || exit 3
BOX=yyz2-d30u08
tt-project/t1783/stage1783.sh $BOX tree-3dba04a274bc || { echo "go1783: stage failed"; exit 3; }
tt-project/t1783/chain1783.sh $BOX sv1 tt-project/t1783/job1.procs; r1=$?
tt-project/t1783/chain1783.sh $BOX sv2 tt-project/t1783/job2.procs; r2=$?
echo "go1783: job1 rc=$r1 job2 rc=$r2"
exit $(( r1 > r2 ? r1 : r2 ))
