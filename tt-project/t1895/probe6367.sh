#!/bin/bash
# probe6367.sh EPOCH: wake probe of task 1895 while the thread test of order 6367 is open (run 7711, 12-15 16:30 PST).
# exit 0 (wake) when the route to yyz2-c31u02 and yyz2-d26u08 answers again and the 30-thread test arm has a line in
# RESULTS or the test driver (job test6367b of run 7711) has ended; or when the clock reaches EPOCH. exit 1 while not.
# Read-only. While the route is down a state/CASE/GONE line of blockwatch ("the box gave no answer") is no reason to
# resume a render: nothing is started before the box has been read (never two copies of one render).
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
R=/home/smarton/fasth3/data/t1895-author/test6367/RESULTS
W="task 1895: waits on the route to yyz2-c31u02 and yyz2-d26u08 and on the 30-thread test arm"
if [ -n "${1:-}" ] && [ "$(date +%s)" -ge "$1" ]; then echo "task 1895: time reached, read the test and the renders"; exit 0; fi
for b in yyz2-c31u02 yyz2-d26u08; do
  timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 $b true > /dev/null 2>&1 || { echo "$W"; exit 1; }
done
if grep -qE 'ex2-s46[ -]t30' $R 2>/dev/null; then echo "task 1895: the route is back and the 30-thread test arm has its line: read RESULTS and act (a, b, c)"; exit 0; fi
timeout 40 $TTP detach --check $ROOT/tt-project/state/runs/7711/test6367b.rc > /dev/null 2>&1; rc=$?
if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the route is back and the test driver has ended (check rc $rc): read its log and start it again"; exit 0; fi
echo "$W"; exit 1
