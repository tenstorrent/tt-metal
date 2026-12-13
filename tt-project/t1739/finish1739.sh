#!/bin/bash
# finish1739.sh [<chain folder>]: after chain1739.sh's collect: the one encode of every timed clip (task 1712's
# ruleB1712.sh: lossless frames -> x264 veryfast crf 17), line A of the first+last clips (first.py, read only, through
# that script), line C with tt-project/t990/bgstab.py (pairs of Flash and LightX2V text against this task's HyperFlow 8
# text clip of the same seed; the clip's own still area for every text clip at six seeds), then the scoring list
# (fasth3-score only). CPU work goes one process at a time through fasth3-cpu (never wrap this script in it).
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=/home/smarton/fasth3/data/t1739; C=${1:-$D/chain}
D12=/home/smarton/fasth3/data/t1712; E=$D/enc; M=$D/measures
PY=$R/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; B=$P/t990/bgstab.py
cd $R || exit 2; mkdir -p $E $M $D/bgviz $D/vb
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
echo "$(now) finish1739 starts"
# 1. the one encode (and line A for the first+last clips)
for m in hf fl lx; do
  [ -e $D/outB/$m/done ] || { echo "$m: no collected clips"; continue; }
  clips=$(python3 -I $P/t1739/tclips.py $D/outB/$m/results.jsonl)
  rm -f $M/$m.rule.txt
  A1712_D=$D bash $P/t1712/ruleB1712.sh $m $clips; echo "$(now) rule $m rc $?"
done
if [ -s $M/lx.rule.txt ]; then
  python3 $P/t1712/lines1712.py $M/lx.rule.txt > $M/lx.lines.txt 2>&1
  python3 $P/t1712/lines1712.py $D12/measures/lx.rule.txt > $M/lx.lines-t1712.txt 2>&1
fi
# 2. line C, pairs: Flash 6 and LightX2V 4 text against HyperFlow 8 text of the same seed (the rule's reference)
for a in "fl flt mos-n243-f6" "lx lxt lmos-n243-f4"; do set -- $a
  : > $M/bg-$2.pairs
  for s in 45 46 47; do
    ref=$E/t1739hf-served-hmos-n243-f8-t-s$s.mp4; arm=$E/t1739$1-served-$3-t-s$s.mp4
    [ -s $ref ] && [ -s $arm ] && echo "$2-s$s $ref $arm" >> $M/bg-$2.pairs
  done
  [ -s $M/bg-$2.pairs ] || { echo "$2: no pair"; continue; }
  rm -f $M/bg-$2.jsonl
  $CPU $PY $B --pairs $M/bg-$2.pairs --out $M/bg-$2.jsonl --viz $D/bgviz > $M/bg-$2.log 2>&1; echo "$(now) bgstab pairs $2 rc $?"
done
# 3. line C, the clip's own still area: every text clip, seeds 42 43 44 (task 1712's encodes) and 45 46 47
for a in "hf hmos-n243-f8" "fl mos-n243-f6" "lx lmos-n243-f4"; do set -- $a
  for s in 42 43 44 45 46 47; do
    if [ $s -le 44 ]; then c=$D12/enc/t1712$1-served-$2-t-s$s.mp4; else c=$E/t1739$1-served-$2-t-s$s.mp4; fi
    [ -s $c ] || continue
    o=$M/bg-one-$1-t-s$s
    [ -s $o.jsonl ] && continue
    $CPU $PY $B --one $c --out $o.jsonl --viz $D/bgviz > $o.log 2>&1; echo "$(now) bgstab one $1 s$s rc $?"
  done
done
python3 -I $P/t1739/table1739.py > $M/ROWS.txt 2>&1
now > $C/MEASURED
# 4. VBench (three fast dimensions) of the new clips through fasth3-score only; exit 75 = no route now
: > $D/score.list
for c in $E/t1739*-s4[567].mp4; do [ -s "$c" ] || continue; n=$(basename $c .mp4)
  echo "$c $n subject_consistency,background_consistency,imaging_quality $D/vb/$n.log" >> $D/score.list
done
if [ -s $D/score.list ]; then
  $P/harness/bin/fasth3-score --list $D/score.list >> $D/score.log 2>&1; echo $? > $D/SCORE_RC
fi
echo "$(now) finish1739 done (score rc $(cat $D/SCORE_RC 2>/dev/null))"
