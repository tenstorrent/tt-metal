#!/bin/bash
# wait1672.sh: the retry_when of task 1672's waiting hand-off (read-only, model-free).
# Exit 0: the chain ended (any outcome, also a chain that died with no rc file), or the wait for the
# yyz2-d30u08 lock passed 45 minutes with no arm started (coordinator, 16:28 EST 12-09: f201 only then).
# Exit 1 with one fixed line while neither.
P=/home/smarton/fasth3/tt-metal/tt-project
R=$P/state/runs/6392/chain1672b.rc
D=/home/smarton/fasth3/data/t1672/chain
T45=1796855400 # 17:30 EST 12-09: 45 minutes after the chain began to wait for the lock
o=$($P/harness/bin/ttp detach --check $R 2>&1)
r=$?
case $r in
  0) echo "chain1672b ended: $(echo "$o" | tail -n 1 | cut -c1-120)"; exit 0 ;;
  1) ;;
  *) echo "the detach check is broken (rc $r): $(echo "$o" | tail -n 1 | cut -c1-120)"; exit $r ;;
esac
if [ "$(date +%s)" -ge $T45 ] && [ ! -e $D/job-1.result ] && ! grep -qs "start arm " $D/jobs-t1672-j1.log; then
  echo "45 minutes on the yyz2-d30u08 lock and no arm of job 1 started"; exit 0
fi
echo "waiting: task 1672's chain (chain1672b) on the yyz2-d30u08 lock"
exit 1
