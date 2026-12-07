#!/bin/bash
# bisect1422.sh: task #1422's switch bisect (RULE.txt step 4, follow-up 12782): one pass 4 as served with ONE speed
# default off at a time, same noise as S, seeds 44, 42, 43, one model load a job (600 s, preemptable, through
# chain1422.sh). Two lanes, so at most two of these jobs sit in blx04's line beside the ladder job (the broker
# keeps 3 jobs a task):
#   lane A: bv (decode tile overlap 64), then ba (all-gather matmul accurate)
#   lane B: bs (SDPA HiFi2), then bf (FF-up HiFi2)
# After each pair the CPU post step (post1422.sh: exports, diff videos, measures, pairs, table) runs and writes
# log/post-bis1.done, then log/post-bis2.done; probe1422.sh wakes the task on each. A comparison only: it lands nothing.
#   ttp detach bisect1422 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1422/bisect1422.sh
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1422; R=/home/smarton/fasth3/private/fast-vs-full
O=/home/smarton/fasth3/data/t1422/out
PLAN=ex4fl-10-f4-eu-s44,ex4fl-10-f4-eu-s42,ex4fl-10-f4-eu-s43
mkdir -p $R/log
kept() { ls $O/$1/$1-ex4fl-10-f4-eu-s*.json 2>/dev/null | grep -c . || true; }
lane() {
  for b in "$@"; do
    if [ "$(kept $b)" -ge 3 ]; then echo "$b: its three clips are kept already" >> $D/bisect.log; echo 0 > $D/$b.done; continue; fi
    bash $D/chain1422.sh $b $b $PLAN - 2 || true
  done
}
post() {  # post <stage> <arms>
  bash $D/post1422.sh > $R/log/post-$1.out 2>&1
  TZ=America/Los_Angeles date '+%F %T %Z' > $R/log/post-$1.done
  $T/harness/bin/ttp progress report result --key "post.$1" "task #1422 post step after the one-switch arms $2: $(kept ${2% *}) and $(kept ${2#* }) clips kept; exported and measured under $R (TABLE.txt); rows are quoted only after the looks" > /dev/null 2>&1 || true
}
rm -f $D/bv.done $D/ba.done $D/bs.done $D/bf.done
lane bv ba & A=$!
lane bs bf & B=$!
while [ ! -e $D/bv.done ] || [ ! -e $D/bs.done ]; do
  kill -0 $A 2>/dev/null || kill -0 $B 2>/dev/null || break
  sleep 60
done
[ -e $R/log/post-bis1.done ] || post bis1 "bv bs"
wait $A $B
post bis2 "ba bf"
echo "bv=$(cat $D/bv.done 2>/dev/null) ba=$(cat $D/ba.done 2>/dev/null) bs=$(cat $D/bs.done 2>/dev/null) bf=$(cat $D/bf.done 2>/dev/null)" > $D/bisect.done
