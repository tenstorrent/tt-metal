#!/bin/bash
# t1081: the wait check of the hand-offs of runs 3943 and 3952 (read-only). VBench runs one clip at a time on blx04's
# places (about 2.2 min a 4 s clip, 4.2 min a 10 s clip, 96 clips, in the cells' order), so the cells end one after another.
# `probe1081.sh` (first wait): exit 0 once the overlap 10 s cell can be judged (its 40 clips have a VBench row and the CPU
#   measures have ended), or at 06:45 PST 12-01 whatever the state (the orders' deadline is 08:00 PST: judge what is
#   final then), or once the detached scoring (score1081) has ended, or once a dddd-vs-ddds note failed three times
#   (it then needs a hand); 1 while it runs; 4 if the scoring died or failed.
# `probe1081.sh end` (last wait): exit 0 once the scoring has ended or at 08:20 PST; 4 if it died.
D=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/data/t1081
RC=$D/state/runs/3943/score1081.rc
vb() { local n=0 f; for f in $R/vb/$1-*.log; do grep -q '^VB ' "$f" 2>/dev/null && n=$((n + 1)); done; echo $n; }
if [ "$1" = report ]; then  # the final wake: the scoring's end, or 07:42 PST (the report is due 08:00 PST)
  if [ "$(date +%s)" -ge 1796139720 ]; then echo "t1081: 07:42 PST reached: report what is final"; exit 0; fi
  echo "t1081 waits on the end of its detached scoring (score1081) or 07:42 PST: VBench rows overlap 10 s $(( $(vb fl4-o32-10s) + $(vb fl4-o64-10s) )) of 40, 4 s $(( $(vb fl4-o32-4s) + $(vb fl4-o64-4s) )) of 40, lofi $(( $(vb fl4-lofi-10s) + $(vb fl4-def-10s) + $(vb fl4-lofi-4s) + $(vb fl4-def-4s) )) of 16"
  $D/harness/bin/ttp detach --check $RC; rc=$?
  [ $rc != 4 ] || { echo "t1081: the scoring ended with a failure: report what is final"; exit 0; }
  exit $rc
fi
if [ "$1" = end ]; then
  if [ "$(date +%s)" -ge 1796142000 ]; then echo "t1081: 08:20 PST reached: judge what is final"; exit 0; fi
  echo "t1081 waits on the end of its detached scoring (score1081): VBench rows lofi 10 s $(( $(vb fl4-lofi-10s) + $(vb fl4-def-10s) )) of 8, 4 s $(( $(vb fl4-lofi-4s) + $(vb fl4-def-4s) )) of 8"
  exec $D/harness/bin/ttp detach --check $RC
fi
if [ "$(date +%s)" -ge 1796136300 ]; then echo "t1081: 06:45 PST reached (deadline 08:00 PST): judge what is final"; exit 0; fi
for w in 4s 10s; do
  if [ ! -e $R/dddd-$w.sent ] && [ "$(cat $R/dddd-$w.tries 2>/dev/null || echo 0)" -ge 3 ] 2>/dev/null; then
    echo "t1081: the dddd-vs-ddds $w note failed three times: see $R/dddd-$w.err"; exit 0
  fi
done
n10=$(( $(vb fl4-o32-10s) + $(vb fl4-o64-10s) )); n4=$(( $(vb fl4-o32-4s) + $(vb fl4-o64-4s) ))
if [ $n10 -ge 40 ] && grep -q 'scoring: the measures' $D/t1081/chain1081.hook.log 2>/dev/null; then
  echo "t1081: the overlap 10 s cell can be judged (VBench rows 10 s $n10 of 40, 4 s $n4 of 40; CPU measures ended)"; exit 0
fi
echo "t1081 waits on its detached scoring (score1081): VBench rows overlap 10 s $n10 of 40, 4 s $n4 of 40; $(tail -1 $D/t1081/chain1081.hook.log 2>/dev/null | cut -c1-110)"
exec $D/harness/bin/ttp detach --check $RC
