#!/bin/bash
# t1793: both cells' reads, one after the other, each under the box's CPU lock.
cd /home/smarton/fasth3/tt-metal || exit 1
rc=0
for TAG in pics voice; do
  tt-project/harness/bin/ttp lock --cpu --timeout 900 yyz2-d30u08 -- bash tt-project/t1793/read1793.sh $TAG || rc=$?
done
exit $rc
