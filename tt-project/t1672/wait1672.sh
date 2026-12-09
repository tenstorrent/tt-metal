#!/bin/bash
# wait1672.sh: the retry_when of task 1672's waiting hand-off (read-only, model-free).
# Exit 0: the chain (chain1672e, run 6419) ended, whatever its outcome, or job 2 (the first job with both
# trees) is on record and the FIRST line is not written yet (marker FIRST-noted in the chain folder).
# Exit 1 with one fixed line while neither (the chain waits by itself while the route to the lane is down). All jobs stay on yyz2-d30u08 (coordinator, 16:55 EST 12-09).
P=/home/smarton/fasth3/tt-metal/tt-project
R=$P/state/runs/6419/chain1672e.rc
D=/home/smarton/fasth3/data/t1672/chain
o=$($P/harness/bin/ttp detach --check $R 2>&1)
r=$?
case $r in
  0 | 4) echo "chain1672e ended (check rc $r): $(echo "$o" | tail -n 1 | cut -c1-120)"; exit 0 ;;
  1) ;;
  *) echo "the detach check is broken (rc $r): $(echo "$o" | tail -n 1 | cut -c1-120)"; exit $r ;;
esac
if [ -e $D/job-2.result ] && [ ! -e $D/FIRST-noted ]; then
  echo "job 2 (both trees) is on record: the FIRST line is due"; exit 0
fi
echo "waiting: task 1672's chain (chain1672e) on the yyz2-d30u08 lock"
exit 1
