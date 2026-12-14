#!/bin/bash
# box1839.sh (task 1839; runs ON yyz2-d30u08, CPUs only, every process at nice 19 and idle io class; no device use):
# crf-23 copies, brightness (rule a), flicker (rule c), bgstab with maps, crops for every background miss (rule b).
# Two chains side by side: A = brightness, crf-23 copies, flicker; B = bgstab (arm pairs and task 1815's misses first,
# then the spread pairs), crops. At most about 30 threads of ours at once (the box has 64 cores, load must stay under 48).
T=/mnt/raid/smarton/fasth3-d30u08; X=$T/t1839; P=$X/post; LT=t1839-served; E=$X/out/$LT; O=$T/t1815/out/t1815-served
PY="nice -n 19 ionice -c3 $T/venv/bin/python -I"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 ENC1781_THREADS=4
mkdir -p $X/enc23 $X/cenc23 $X/rows $X/viz $X/crops $X/logs $P/bg
S="42 43 44 45 46 47 48 49 50 51"; SC=42,43,44,45,46,47,48,49,50,51
echo "BOX1839 start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" > $X/logs/box.log
have() { [ -s $E/$LT-st1s-n243-f4-t-s$1-d3.mp4 ] && [ -s $E/$LT-st1s-n243-f4-t-s$1-d3-r.mp4 ] && [ -s $E/$LT-st1s-n243-f6-t-s$1-d5.mp4 ]; }
(
  $PY $P/read1839.py bright $X/rows/bright.json $E $LT $X/console $SC > $X/logs/bright.log 2>&1 &
  toks=""; for s in $S; do have $s && toks="$toks st1s-n243-f4-t-s$s-d3 st1s-n243-f4-t-s$s-d3-r st1s-n243-f6-t-s$s-d5"; done
  echo $toks | tr ' ' '\n' | xargs -P 3 -I{} $PY $P/enc1781a.py $X/enc23 $E $LT {} > $X/logs/enc.log 2>&1
  for s in $S; do echo lx-st1s-t-s$s; done | xargs -P 3 -I{} $PY $P/enc1781a.py $X/cenc23 $X/console ttc {} >> $X/logs/enc.log 2>&1
  for s in $S; do have $s && echo $s; done | xargs -P 5 -I{} sh -c "$PY $P/read1839.py flick $X/rows/flick-s{}.json $X/enc23 $LT $X/cenc23 {} > $X/logs/flick-s{}.log 2>&1"
  wait
  echo "A done $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $X/logs/box.log
) &
(
  : > $P/bg/all.pairs
  for s in $S; do have $s || continue
    echo "st1s-n243-f4-t-s$s-d3-r $E/$LT-st1s-n243-f4-t-s$s-d3.mp4 $E/$LT-st1s-n243-f4-t-s$s-d3-r.mp4" > $P/bg/1-arm-s$s.pairs
    echo "six-s$s $E/$LT-st1s-n243-f4-t-s$s-d3.mp4 $E/$LT-st1s-n243-f6-t-s$s-d5.mp4" > $P/bg/3-six-s$s.pairs
    n=$((s+1)); have $n || n=42
    echo "nb-s$s $E/$LT-st1s-n243-f4-t-s$s-d3.mp4 $E/$LT-st1s-n243-f4-t-s$n-d3.mp4" > $P/bg/4-nb-s$s.pairs
  done
  for k in st1s-n243-f4-t-s43 ex4s-n243-f4-e-s42 ex4s-n243-f4-e-s43; do
    echo "o15-$k-d3-r $O/t1815-served-$k-d3.mp4 $O/t1815-served-$k-d3-r.mp4" > $P/bg/2-o15-$k.pairs
  done
  cat $P/bg/1-*.pairs $P/bg/2-*.pairs > $P/bg/all.pairs
  run() { ls $P/bg/$1*.pairs | xargs -P $2 -I{} sh -c "f={}; n=\$(basename \$f .pairs); $PY $P/bgstab.py --pairs \$f --out $X/rows/bg-\$n.jsonl --viz $X/viz > $X/logs/bg-\$n.log 2>&1"; }
  run '[12]-' 7
  cat $X/rows/bg-[12]-*.jsonl > $X/rows/bg-miss.jsonl
  echo "B bgstab arm pairs done $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $X/logs/box.log
  ( run '[34]-' 6; echo "B spread pairs done $(date +%T)" >> $X/logs/box.log ) &
  OMP_NUM_THREADS=2 $PY $P/read1839.py cropall $X/crops $X/rows/bg-miss.jsonl $P/bg/all.pairs $X/viz > $X/logs/crops.log 2>&1
  echo "B crops done $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $X/logs/box.log
  wait
) &
wait
echo "BOX1839 DONE $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $X/logs/box.log
