#!/bin/bash
# lane1622.sh: task 1622's four seed-44 first + last pairs (Flash, 6 forwards, table floor on against off) on lane
# yyz2-c21u08, one cell after the other, each in holds of at most 570 s under `ttp lock yyz2-c21u08`
# (lanehold1622.sh), then each cell's clip files (json, mp4, rows, lossless frames, audio, noise record) to blx04.
# Others' waiting jobs go first: every hold queues at the lock anew, nothing is preempted.
#   ttp detach lane1622 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1622/lane1622.sh
# A cell that is fetched is skipped, so a second start resumes. Last line: LANE1622 DONE rc=<0 all four, 1 some missing>.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1622
L=${LANE1622_BOX:-yyz2-c21u08}; T=${LANE1622_DIR:-/mnt/raid/smarton/fasth3-c21u08}
R=/home/smarton/fasth3/data/t1622/out
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "lane1622 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
end=$(($(date +%s) + ${LANE1622_WALL:-18000})); missing=0; mkdir -p $R
for C in fl10-1536x672:243:300 fl10-768x1344:243:300 fl15-1536x672:362:330 fl15-768x1344:362:330; do
  CELL=${C%%:*}; rest=${C#*:}; N=${rest%%:*}; B1=${rest#*:}; TOK=ex4s-z${CELL#*-}-n$N-f6-e-s44
  [ -e $R/$CELL.fetched ] && { say "$CELL: fetched before"; continue; }
  holds=0; tries=0; rc=1
  while [ $holds -lt 4 ] && [ $tries -lt 200 ] && [ $(date +%s) -lt $end ]; do
    tries=$((tries + 1))
    ttp lock $L -- bash $D/lanehold1622.sh $TOK $CELL $B1; rc=$?
    say "$CELL hold try $tries: rc $rc"
    case $rc in
      0) break ;;
      7) holds=$((holds + 1)) ;;
      75|255) sleep 60 ;;
      *) break ;;
    esac
  done
  if [ $rc != 0 ]; then
    say "$CELL: the pair is not rendered (rc $rc)"; missing=$((missing + 1))
    # a failed job (6), missing input (3), bad call (2) or a chip count under 32 (4) would repeat on the next cell
    case $rc in 2|3|4|6) echo "LANE1622 DONE rc=$rc"; exit $rc ;; esac
    continue
  fi
  ok=1
  for A in flashon-t1622-$CELL flashoff-t1622-$CELL; do
    mkdir -p $R/$A/frames $R/$A/noise
    timeout 900 rsync -a -e "$S" $L:$T/out/$A/$A-$TOK.json $L:$T/out/$A/$A-$TOK.mp4 $L:$T/out/$A/$A-$TOK.rows.npy \
      $L:$T/out/$A/results.jsonl $L:$T/out/$A/times.json $L:$T/out/$A/run.log $L:$T/out/$A/progress.jsonl \
      $L:$T/out/$A/setup.jsonl $R/$A/ || { say "fetch failed: $A"; ok=0; }
    timeout 1500 rsync -a -e "$S" $L:$T/out/$A/frames/$A-$TOK.yuv $R/$A/frames/ || { say "no frames file fetched: $A"; ok=0; }
    timeout 300 rsync -a -e "$S" $L:$T/out/$A/frames/$A-$TOK.audio.npy $R/$A/frames/ || say "no audio file fetched: $A"
    timeout 300 rsync -a -e "$S" "$L:$T/out/$A/noise/*.json" $R/$A/noise/ || say "no noise record fetched: $A"
  done
  if [ $ok = 1 ]; then touch $R/$CELL.fetched; say "$CELL: fetched"; else missing=$((missing + 1)); fi
done
rc=0; [ $missing = 0 ] || rc=1
say "end: $missing of 4 cells missing"
echo "LANE1622 DONE rc=$rc"
exit $rc
