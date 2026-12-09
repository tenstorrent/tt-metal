#!/bin/bash
# t1666: the closing steps after the lane runs (box1666.sh), run by hand inside a worker run of task 1666. It reads
# the newest box1666-<lane>-*.log of the run folder given, writes t1666/scratch/FINISH (the lines a hand-off needs)
# and, when yyz2-c21u08's clean-up of tasks 1634 and 1656 ended clean, posts the note of what was removed and closes
# ledger entry 8583 (and the entries named in scratch/close-ids, one id a line). It does that once (scratch/closed8583).
#   finish1666.sh [run folder, default state/runs/6439]
# Exit 0 both lanes done and c21u08 clean; 1 a lane run has not ended; 4 a lane run ended with another code or the
# clean-up was not clean: read FINISH.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=${1:-$P/state/runs/6439}; S=$P/t1666/scratch; O=$S/FINISH; out=0
cd /home/smarton/fasth3/tt-metal || exit 3
: > $O.tmp
for a in c21u08 d30u08; do
  l=$(ls -t $R/box1666-$a-*.log 2> /dev/null | head -n 1)
  [ -n "$l" ] || { echo "LANE yyz2-$a: no log under $R" >> $O.tmp; out=4; continue; }
  if [ ! -e ${l%.log}.rc ]; then echo "LANE yyz2-$a: still runs or waits ($(tail -n 1 $l | cut -c1-150))" >> $O.tmp; [ $out != 0 ] || out=1; continue; fi
  rc=$(cat ${l%.log}.rc)
  echo "LANE yyz2-$a rc=$rc log=$l result=[$(cat $S/stage-yyz2-$a/RESULT 2> /dev/null)]" >> $O.tmp
  grep -aE '^(REPLACED|ALREADY|ASIDE|SKIP|LEFT|DONE-stage|REMOVED|REMOVING|FACTOR|BACK) |another base|nothing changed|box1666 [^ ]+: (swap|ledger|undo|clean)' $l | cut -c1-230 >> $O.tmp
  [ "$rc" = 0 ] || out=4
done
l=$(ls -t $R/box1666-c21u08-*.log 2> /dev/null | head -n 1)
if [ -n "$l" ] && [ -e ${l%.log}.rc ] && [ "$(cat ${l%.log}.rc)" = 0 ]; then
  if grep -q 'undo1634c rc 0 *$' $l && grep -q 'undo1656 rc 0 *$' $l && grep -q 'clean-up rc 0 *$' $l \
    && grep -qE '^FACTOR left in cache \(4 levels\): 0( |$)' $l && grep -qF 'LEFT of 1634/1656: []' $l; then
    echo "CLEANUP yyz2-c21u08: clean" >> $O.tmp
    if [ ! -e $S/closed8583 ]; then
      rem=$(grep -aE '^REMOVING |^REMOVED in/' $l | sed -e 's/^REMOVING //' -e 's/^REMOVED //' | tr '\n' ';' | cut -c1-400)
      ttp note "yyz2-c21u08: the files of tasks 1634 and 1656 are cleared from FastH3's lane folder /mnt/raid/smarton/fasth3-c21u08 (follow-up 17776 of task 1634): undo1634c.sh and undo1656.sh ended 0 (tree-941295c29c7f, t1634c, tasks/t1634c-*.env, out/fl1634*, jobs/k1634*, tmp/stage1634c, t1656); also removed: $rem no name with 'factor' is left 4 levels under cache; ledger entry 8583 is closed" >> $O.tmp 2>&1
      for id in 8583 $(cat $S/close-ids 2> /dev/null); do
        ttp machines change close $id >> $O.tmp 2>&1 && echo "CLOSED ledger entry $id" >> $O.tmp || { echo "CLOSE of ledger entry $id failed" >> $O.tmp; out=4; }
      done
      [ $out = 4 ] || : > $S/closed8583
    else echo "ledger entry 8583: closed by an earlier call" >> $O.tmp
    fi
  else
    echo "CLEANUP yyz2-c21u08: NOT clean: $(grep -aE 'undo1634c rc|undo1656 rc|clean-up rc|^FACTOR|^LEFT of' $l | cut -c1-120 | tr '\n' '|')" >> $O.tmp; out=4
  fi
fi
echo "FINISH exit $out at $(TZ=America/Toronto date '+%H:%M EST %m-%d')" >> $O.tmp
mv -f $O.tmp $O; cat $O
exit $out
