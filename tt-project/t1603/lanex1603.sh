#!/bin/bash
# lanex1603.sh: seeds 42 and 43 of the 10 s 1536x672 text pair (rung 73728 on / off 76800) on lane yyz2-c21u08, holds
# of at most 570 s under `ttp lock yyz2-c21u08` (laneholdx1603.sh), then the clip files to blx04's record folder and
# the rows, look rows, pairs and 2x crops through afterx1603.sh (yyz2-c31u02, from each clip's own mp4).
#   ttp detach lanex1603 --idle-ok "waits on the yyz2-c21u08 lock, then on the CPU host" -- bash tt-project/t1603/lanex1603.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1603; L=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
R=/home/smarton/fasth3/data/t1526/out
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "lanex1603 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
holds=0; tries=0; rc=1; end=$(($(date +%s) + ${LANEP1603_WALL:-9000}))
while [ $holds -lt 4 ] && [ $tries -lt 150 ] && [ $(date +%s) -lt $end ]; do
  tries=$((tries + 1))
  ttp lock $L -- bash $D/laneholdx1603.sh; rc=$?
  say "hold try $tries: rc $rc"
  case $rc in
    0) break ;;
    7) holds=$((holds + 1)) ;;
    75|255) sleep 60 ;;
    *) break ;;
  esac
done
[ $rc = 0 ] || { say "the pairs are not rendered (rc $rc)"; echo "AFTER1603X DONE rc=$rc"; exit $rc; }
for A in flashon-t1603-x10 flashoff-t1603-x10; do
  mkdir -p $R/$A/frames $R/$A/noise
  for TOK in mos-z1536x672-n243-f6-t-s42 mos-z1536x672-n243-f6-t-s43; do
    timeout 900 rsync -a -e "$S" $L:$T/out/$A/$A-$TOK.json $L:$T/out/$A/$A-$TOK.mp4 $L:$T/out/$A/$A-$TOK.rows.npy $R/$A/ \
      || { say "fetch failed: $A $TOK"; echo "AFTER1603X DONE rc=5"; exit 5; }
    timeout 300 rsync -a -e "$S" $L:$T/out/$A/frames/$A-$TOK.audio.npy $R/$A/frames/ || say "no audio file fetched: $A $TOK"
  done
  timeout 900 rsync -a -e "$S" $L:$T/out/$A/results.jsonl $L:$T/out/$A/times.json $L:$T/out/$A/run.log \
    $L:$T/out/$A/progress.jsonl $L:$T/out/$A/setup.jsonl $R/$A/ || { say "fetch failed: $A"; echo "AFTER1603X DONE rc=5"; exit 5; }
  timeout 300 rsync -a -e "$S" "$L:$T/out/$A/noise/*.json" $R/$A/noise/ || say "no noise record fetched: $A"
done
say "fetched"; touch $D/lanex1603.fetched
exec bash $D/afterx1603.sh
