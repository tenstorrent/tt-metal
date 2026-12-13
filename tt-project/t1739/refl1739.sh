#!/bin/bash
# refl1739.sh <pid of flashc1739.sh>: the route to yyz2-c21u08 dropped 04:44-04:55 PST on 12-13 and cut the fetch of
# the stock Flash packs (seeds 46 and 47). This collects that label again (complete files are skipped; no device job),
# and if the chain has by then measured without all stock or arm clips, runs the chain again: its markers skip the
# device jobs and every step that is done. Ends with chainF/REFL_DONE, or chainF/REFL_FAILED and exit 4.
CH=${1:-0}
source <(sed -n '16,/^say "chain1739 starts/p' /home/smarton/fasth3/tt-metal/tt-project/t1739/chain1739.sh | sed '$d')
C=$D/chainF; LOG=$C/refl.log
say "refl1739 starts (pid $$), chain pid $CH"
i=0
while [ ! -e $D/outB/fl/done ] && [ $i -lt 5 ]; do
  i=$((i+1)); collect fl && break
  say "collect fl again: try $i failed"; sleep 60
done
[ -e $D/outB/fl/done ] || { say "refl1739: stock frames still missing after $i tries"; now > $C/REFL_FAILED; exit 4; }
[ -e $C/FAILED ] && mv $C/FAILED $C/FAILED.route-drop
n=0; while [ "$CH" -gt 1 ] && kill -0 $CH 2>/dev/null; do n=$((n+1)); [ $n -gt 480 ] && break; sleep 30; done
a=$(grep -c '^stockt-vs-ttc' $C/lineC.list 2>/dev/null); a=${a:-0}
b=$(grep -c '^sol5d1t-vs-ttc' $C/lineC.list 2>/dev/null); b=${b:-0}
if [ "$a" -lt 4 ] || [ "$b" -lt 4 ]; then
  say "the chain measured with $a stock and $b arm clips against Console: it runs again (device jobs are done and skipped)"
  [ -e $C/FAILED ] && mv $C/FAILED $C/FAILED.2
  rm -f $C/DONE
  bash $P/t1739/flashc1739.sh >> $C/refl-chain.log 2>&1; say "second chain run rc $?"
fi
now > $C/REFL_DONE; say "refl1739 done"
