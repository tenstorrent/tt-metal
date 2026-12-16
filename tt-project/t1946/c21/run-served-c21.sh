#!/bin/bash
# Task 1946: waits for the staging (t1946-stage2.rc = 0), checks both labels on the box (no device), then sends the served-tree and
# 12-13-tree arms through chain1946c.sh to the c21u08 broker. Detached; log in the run folder.
cd /home/smarton/fasth3/tt-metal || exit 2
R=$1; Q=/mnt/raid/smarton/fasth3-c21u08/t1946; K=tt-project/t1946/c21
while [ ! -s $R/t1946-stage2.rc ]; do sleep 20; done
[ "$(cat $R/t1946-stage2.rc)" = 0 ] || { echo "staging rc $(cat $R/t1946-stage2.rc)"; exit 3; }
for l in s-served o-1213; do ssh -n -o BatchMode=yes yyz2-c21u08 "bash $Q/bin/job1946c.sh $l check 1p-af+6f-af" | tail -2 || exit 4; done
exec bash $K/chain1946c.sh t1946d "s-served:bash,$Q/bin/job1946c.sh,s-served,run,1p-af:10:served tree 1p-af" "o-1213:bash,$Q/bin/job1946c.sh,o-1213,run,6f-af+1p-af:10:12-13 tree 6f-af 1p-af"
