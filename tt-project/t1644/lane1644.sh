#!/bin/bash
# Task 1644 (modelled on t1622/lane1622.sh): the render chain. Per cell one hold of the lane (lanehold1644.sh under
# `ttp lock`), then the small files of the four clips are fetched (clip records, the driver's mp4s, logs, noise
# records) and <cell>.small is touched. The lossless frames are fetched by fetch1644.sh, so no render waits on them.
# Order (coordinator, 07:47 EST 12-09): 10 s 768x1344 first, 15 s 1536x672 last.
# Launch: ttp detach lane1644 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1644/lane1644.sh
# Last line: LANE1644 DONE rc=<n> (0 every cell rendered and its small files here).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1644
L=${LANE1644_BOX:-yyz2-c21u08}; T=${LANE1644_DIR:-/mnt/raid/smarton/fasth3-c21u08}
R=/home/smarton/fasth3/data/t1644/out
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "lane1644 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
end=$(($(date +%s) + ${LANE1644_WALL:-18000})); missing=0; mkdir -p $R
for C in fl10-768x1344:243:300 fl15-768x1344:362:330 fl10-1536x672:243:300 fl15-1536x672:362:330; do
  CELL=${C%%:*}; rest=${C#*:}; N=${rest%%:*}; B1=${rest#*:}; SIZE=${CELL#*-}
  [ -e $R/$CELL.small ] && { say "$CELL: here before"; continue; }
  holds=0; tries=0; rc=1
  while [ $holds -lt 4 ] && [ $tries -lt 200 ] && [ $(date +%s) -lt $end ]; do
    tries=$((tries + 1))
    ttp lock $L -- bash $D/lanehold1644.sh $CELL $N $B1; rc=$?
    say "$CELL hold try $tries: rc $rc"
    case $rc in
      0) break ;;
      7) holds=$((holds + 1)) ;;
      75|255) sleep 60 ;;
      *) break ;;
    esac
  done
  if [ $rc != 0 ]; then
    say "$CELL: the clips are not all rendered (rc $rc)"; missing=$((missing + 1))
    case $rc in 2|3|4|6) echo "LANE1644 DONE rc=$rc"; exit $rc ;; esac
    continue
  fi
  ok=1
  for A in flashon-t1644-$CELL flashoff-t1644-$CELL; do
    mkdir -p $R/$A/frames $R/$A/noise
    for SEED in 42 43; do
      TOK=ex4s-z$SIZE-n$N-f6-e-s$SEED
      timeout 600 rsync -a -e "$S" $L:$T/out/$A/$A-$TOK.json $L:$T/out/$A/$A-$TOK.mp4 $L:$T/out/$A/$A-$TOK.rows.npy $R/$A/ \
        || { say "fetch failed: $A $TOK"; ok=0; }
      timeout 300 rsync -a -e "$S" $L:$T/out/$A/frames/$A-$TOK.audio.npy $R/$A/frames/ || say "no audio file fetched: $A $TOK"
    done
    timeout 300 rsync -a -e "$S" $L:$T/out/$A/results.jsonl $L:$T/out/$A/times.json $L:$T/out/$A/run.log \
      $L:$T/out/$A/progress.jsonl $L:$T/out/$A/setup.jsonl $R/$A/ || say "a log file is not fetched: $A"
    timeout 300 rsync -a -e "$S" "$L:$T/out/$A/noise/*.json" $R/$A/noise/ || say "no noise record fetched: $A"
  done
  if [ $ok = 1 ]; then touch $R/$CELL.small; say "$CELL: small files here"; else missing=$((missing + 1)); fi
done
rc=0; [ $missing = 0 ] || rc=1
say "end: $missing of 4 cells missing"
echo "LANE1644 DONE rc=$rc"
exit $rc
