#!/bin/bash
# Task 2055: what follows chain c1 (job j1), model-free, after task 2040's seq2040.sh: wait for it, gate it, write its
# seconds table, read it. The parts that load blx04's own CPUs (background stability, crops) wait for chain c2 (the
# 10-at-once job j2), so they never run beside a timed job of ours; the parts on yyz2-c31u02 and the scoring run at once.
# The judge runs again at the end, when every reader's rows are there. Marker: <data>/seq.done holds the exit code.
# usage: ttp detach t2055-seq --idle-ok "waits on the blx04 broker and on CPU reads on yyz2-c31u02" -- bash seq2055.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t2055; Q=/home/smarton/fasth3/data/t2055
ARMS="fast31a fast32a fast32r"
rc=9; rm -f $Q/seq.done; trap 'echo $rc > $Q/seq.done' EXIT
say() { echo "seq2055 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*" | tee -a $Q/seq.log; }
n=0
while [ ! -f $Q/c1.done ]; do n=$((n + 1)); [ $n -gt 240 ] && { say "chain c1 did not end in 4 h"; rc=4; exit 4; }; sleep 60; done
say "chain c1 ended with $(cat $Q/c1.done)"
[ "$(cat $Q/c1.done)" = 0 ] || { rc=5; exit 5; }
mkdir -p $Q/read
python3 $T/secs2055.py $Q/out/j1/clips.jsonl > $Q/read/secs-j1.txt 2>&1 || say "secs failed"
python3 $T/gate2055.py $Q/out/j1 $ARMS 2>&1 | tee -a $Q/seq.log; [ ${PIPESTATUS[0]} = 0 ] || { say "gate j1 missed: reads not started"; rc=6; exit 6; }
export T2055_STAMP="blx04 $(TZ=America/Los_Angeles date '+%m-%d') 0f426385c2fe"
AFTER_PARTS=remote bash $T/after2055.sh j1 $ARMS >> $Q/after-j1.log 2>&1 &
A=$!
n=0
while [ ! -f $Q/c2.done ]; do n=$((n + 1)); [ $n -gt 240 ] && { say "chain c2 did not end in 4 h"; break; }; sleep 30; done
say "chain c2 ended with $(cat $Q/c2.done 2>/dev/null)"
AFTER_PARTS=local bash $T/after2055.sh j1 $ARMS >> $Q/after-j1.log 2>&1; say "after2055 j1 local rc=$?"
wait $A; say "after2055 j1 remote rc=$?"
rc=0
for ARM in $ARMS; do
  R=$Q/read/$ARM
  python3 $T/judge2055.py $ARM --forwards --vb-left "$Q/score/j1-srv-s%s.log" --vb-right "$Q/score/j1-$ARM-s%s.log" > $R/judge-$ARM.txt 2>&1 \
    || { say "judge failed for $ARM"; rc=2; }
done
say "done rc=$rc"
exit $rc
