#!/bin/bash
# t1013 scoring loop (CPU only): scores the clips of the device chain as they arrive, until the chain has ended and
# nothing is left. Per part (a, t, b):
#   VBench subject consistency, background consistency and imaging quality through fasth3-score --list (blx04's 4
#     places; more than 4 clips at once go to the exabox nodes' CPUs by the tool itself)
#   sharpness and audio level per clip (measure1013.py) and the background-stability rows of each finished pair
#     (t990/bgstab.py), one process at a time through fasth3-cpu
# and once 5 pairs of a part are scored (its first two jobs), a `ttp note` with their per-seed rows.
#   ttp detach --step none --resumable --idle-ok "waits on the device chain and on scoring places" score1013 -- \
#     bash <this folder>/score1013.sh <the chain's rc file>
set -o pipefail
RC=${1:?the chain rc file}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1013
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S=/home/smarton/fasth3/private/stepcache-nt-20seeds
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
mkdir -p $S/bgstab; stuck=0
while :; do
  fin=0; [ -e "$RC" ] && fin=1   # read before the scan: a clip made during the scan is seen by the next round
  work=0
  for part in a t b; do
    O=$R/e2e/$part; [ -d $O ] || continue
    mkdir -p $O/vb; : > $O/vb.list; : > $O/bg.pairs
    for g in $O/gen_*_s*_off.json $O/gen_*_s*_default.json; do
      [ -r "$g" ] || continue
      tag=$(basename $g .json); tag=${tag#gen_}
      [ -r $O/$tag.mp4 ] || continue
      grep -qs '^VB ' $O/vb/$tag.log || \
        echo "$O/$tag.mp4 t1013_${part}_$tag subject_consistency,background_consistency,imaging_quality $O/vb/$tag.log" >> $O/vb.list
    done
    if [ -s $O/vb.list ]; then
      work=1; say "part $part: VBench on $(wc -l < $O/vb.list) clips"
      $P/harness/bin/fasth3-score --list $O/vb.list >> $O/vb.out 2>&1 || say "part $part: fasth3-score rc=$?"
      left=0; while read -r _ _ _ log; do grep -qs '^VB ' $log || left=$((left + 1)); done < $O/vb.list
      if [ $left -ge "$(wc -l < $O/vb.list)" ]; then   # a round that scored nothing: wait, and give up after 6
        stuck=$((stuck + 1)); say "part $part: no clip scored this round ($stuck)"
        [ $stuck -ge 6 ] && { say "scoring makes no progress: stopped"; exit 3; }
        sleep 120
      else stuck=0; fi
    fi
    $P/harness/bin/fasth3-cpu $PY -I $D/measure1013.py $O 2>&1 | grep -v '^$' || true
    for off in $O/*_s*_off.mp4; do
      [ -r "$off" ] || continue
      b=$(basename $off _off.mp4)
      [ -r $O/${b}_default.mp4 ] && [ -r $O/gen_${b}_default.json ] && ! grep -qs "\"label\": \"$b\"" $O/bg.jsonl \
        && echo "$b $off $O/${b}_default.mp4" >> $O/bg.pairs
    done
    if [ -s $O/bg.pairs ]; then
      work=1; rm -f $O/bg.new.jsonl
      $P/harness/bin/fasth3-cpu $PY $P/t990/bgstab.py --pairs $O/bg.pairs --out $O/bg.new.jsonl --viz $S/bgstab \
        >> $O/bg.log 2>&1 || say "part $part: bgstab rc=$?"
      [ -s $O/bg.new.jsonl ] && cat $O/bg.new.jsonl >> $O/bg.jsonl && say "part $part: background rows $(wc -l < $O/bg.jsonl)"
      while read -r b _; do   # a pair that gave no row is not tried again
        grep -qs "\"label\": \"$b\"" $O/bg.jsonl || echo "{\"label\": \"$b\", \"valid\": false, \"error\": \"no row, see bg.log\"}" >> $O/bg.jsonl
      done < $O/bg.pairs
    fi
    $PY -I $D/rows1013.py $part > $O/rows.txt.tmp 2>&1 && mv $O/rows.txt.tmp $O/rows.txt
    n=$(grep -c '^seed ' $O/rows.txt 2>/dev/null || true)
    if [ "${n:-0}" -ge 5 ] && [ ! -e $D/first-rows.$part.sent ]; then
      $PY -I $D/rows1013.py $part --note > $D/first-rows.$part.txt
      ttp note "$(cat $D/first-rows.$part.txt)" > /dev/null 2>&1 && date > $D/first-rows.$part.sent \
        || say "part $part: the first-rows note was not taken (text in $D/first-rows.$part.txt)"
    fi
  done
  [ $fin = 1 ] && [ $work = 0 ] && break
  [ $work = 0 ] && sleep 60
done
say "scoring done: $(cat $R/e2e/*/rows.txt 2>/dev/null | grep -c '^seed ') pairs scored"
