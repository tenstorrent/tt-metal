#!/bin/bash
# Task 1998: what follows chain c1 (job j1), model-free: wait for it, gate it, read it (after1998.sh j1 sol3) while job j2
# (srv / qkv / sol3qkv) goes through the broker, read j2, and send the proxy job j3 (small05) only when j1 and j2 each
# took one try (the plan's about 30 box-minutes). A gate miss stops before the next job: the worker decides then.
# The reads on blx04's own CPUs run before the next job is sent, never beside a timed job of ours; box-hours are booked
# by the worker from the broker's runtime of each job id in chain-steps.log.
# usage: ttp detach t1998-seq --idle-ok "waits on the blx04 broker and on CPU reads on yyz2-c31u02" -- bash seq1998.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1998; Q=/home/smarton/fasth3/data/t1998; K=$Q/job
say() { echo "seq1998 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*" | tee -a $Q/seq.log; }
# the promised time of each blx04 submit (spec update 13:40 PST 12-16: blx04 due 16:30), HHMM
DUE=${T1998_DUE:-1630}
n=0
while [ ! -f $Q/c1.done ]; do n=$((n + 1)); [ $n -gt 300 ] && { say "chain c1 did not end in 5 h"; exit 4; }; sleep 60; done
say "chain c1 ended with $(cat $Q/c1.done)"
python3 $T/gate1998.py $Q/out/j1 sol3 srv srv2 | tee -a $Q/seq.log; [ ${PIPESTATUS[0]} = 0 ] || { say "gate j1 missed: j2 not sent"; exit 5; }
AFTER_PARTS=local bash $T/after1998.sh j1 sol3 >> $Q/after-j1.log 2>&1; say "after1998 j1 local rc=$?"
AFTER_PARTS=remote bash $T/after1998.sh j1 sol3 >> $Q/after-j1.log 2>&1 &
A1=$!
bash $K/chain1998.sh c2 j2:2:$DUE >> $Q/seq-c2.log 2>&1; say "chain c2 ended rc=$?"
wait $A1; say "after1998 j1 rc=$?"
python3 $T/gate1998.py $Q/out/j2 sol3qkv srv qkv | tee -a $Q/seq.log; [ ${PIPESTATUS[0]} = 0 ] || { say "gate j2 missed"; exit 6; }
AFTER_PARTS=local bash $T/after1998.sh j2 qkv sol3qkv >> $Q/after-j2.log 2>&1; say "after1998 j2 local rc=$?"
AFTER_PARTS=remote bash $T/after1998.sh j2 qkv sol3qkv >> $Q/after-j2.log 2>&1 &
A2=$!
if [ "$(grep -c ' try [0-9]*: job ' $Q/chain-steps.log)" = 2 ]; then
  bash $K/chain1998.sh c3 j3:1:$DUE >> $Q/seq-c3.log 2>&1; say "chain c3 ended rc=$?"
  if python3 $T/gate1998.py $Q/out/j3 - srv small05 | tee -a $Q/seq.log; then bash $T/after1998.sh j3 small05 >> $Q/after-j3.log 2>&1; say "after1998 j3 rc=$?"; fi
else
  say "j3 not sent: j1 and j2 took more than one try each"
fi
wait $A2; say "after1998 j2 rc=$?"
say "seq done"
