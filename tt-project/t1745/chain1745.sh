#!/bin/bash
# chain1745.sh: task 1745's CPU chain on the TT Console clips, one process at a time through fasth3-cpu:
#   1 the rows' encode step on every delivered clip      2 lines A, B on the encoded picture clips (lines1745.sh)
#   3 line B3's luma offset on our own first+last rows   4 line C pairs (t990/bgstab.py, read only)
#   5 stills for line E                                  6 lines A, B on the delivered files
#   7 the camera of Console's picture clips (bgstab --one)
# Each step skips what exists, so a rerun resumes. No device job. Marker: measures/CHAIN-<step>.done
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines; T=/home/smarton/fasth3/data/t1712/enc
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; TTP=$P/harness/bin/ttp
LAST=/home/smarton/fasth3/data/t1431/frames/ex4-last.png
E=$D/enc; M=$D/measures; S=$D/stills; mkdir -p $E $M $S; cd $P/t1745
PICS="ttc-lx-ex4s-a-s44 ttc-lx-ex4s-a-s42 ttc-lx-ex4s-a-s43 ttc-lx-ex4s-e-s44 ttc-lx-ex4s-e-s42 ttc-lx-ex4s-e-s43"
TEXT="ttc-lx-mos-t-s44 ttc-lx-mos-t-s42 ttc-lx-mos-t-s43 ttc-lx-ex4s-t-s44 ttc-lx-ex4s-t-s42 ttc-lx-ex4s-t-s43"
mark() { touch $M/CHAIN-$1.done; $TTP progress report result --key "chain-$1" "task 1745 chain step $1 done" > /dev/null 2>&1; echo "chain1745: $1 done $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"; }

$P/t1745/enc1745.sh $PICS $TEXT ttc-lx-ex4s-a-s44r2; mark enc
V=enc $P/t1745/lines1745.sh $PICS; mark lines-enc

if [ ! -s $M/ours.b3.txt ]; then
  for g in t1712lx-served-lex4s-n243-f4-e t1712hf-served-hex4s-n243-f8-e t1712fl-served-ex4s-n243-f6-e em-ex4fl-10-f4-eu; do
    $CPU $PY -I $P/t1712/tmp/b3.py $LAST $T/$g-s44.mp4 $T/$g-s42.mp4 $T/$g-s43.mp4 >> $M/ours.b3.tmp 2>> $M/console.err
  done
  mv $M/ours.b3.tmp $M/ours.b3.txt
fi
mark b3-ours

# line C. Console's own figure: its text clip over our HyperFlow 8 text clip of the same seed number (the reference
# LightX2V has in RULE.txt). Against a row: the row's clip over Console's clip of the same mode and seed number.
: > $M/bg.pairs
for s in 44 42 43; do
  echo "ttc-own-s$s $T/t1712hf-served-hmos-n243-f8-t-s$s.mp4 $E/ttc-lx-mos-t-s$s.mp4" >> $M/bg.pairs
  echo "lxt-vs-ttc-s$s $E/ttc-lx-mos-t-s$s.mp4 $T/t1712lx-served-lmos-n243-f4-t-s$s.mp4" >> $M/bg.pairs
done
for s in 44 42 43; do
  echo "hft-vs-ttc-s$s $E/ttc-lx-mos-t-s$s.mp4 $T/t1712hf-served-hmos-n243-f8-t-s$s.mp4" >> $M/bg.pairs
  echo "flt-vs-ttc-s$s $E/ttc-lx-mos-t-s$s.mp4 $T/t1712fl-served-mos-n243-f6-t-s$s.mp4" >> $M/bg.pairs
  echo "emt-vs-ttc-s$s $E/ttc-lx-ex4s-t-s$s.mp4 $T/em-ex4t-10-f8r3-2p-s$s.mp4" >> $M/bg.pairs
done
while read -r label ref arm; do
  [ -s $M/bg-$label.jsonl ] && continue
  echo "$label $ref $arm" > $M/bg-$label.pairs
  $CPU $PY -I $P/t990/bgstab.py --pairs $M/bg-$label.pairs --out $M/bg-$label.tmp --viz $M/bgviz > $M/bg-$label.log 2>&1 && mv $M/bg-$label.tmp $M/bg-$label.jsonl
  echo "chain1745: bg $label $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  $TTP progress report result --key "bg-$label" "line C pair $label read" > /dev/null 2>&1
done < $M/bg.pairs
mark bg

for c in ttc-lx-ex4s-a-s44 ttc-lx-ex4s-e-s44 ttc-lx-mos-t-s44 ttc-lx-ex4s-t-s44; do
  [ -s $S/$c.png ] || $CPU ffmpeg -nostdin -v error -y -i $E/$c.mp4 -vf "select='eq(n,0)+eq(n,8)+eq(n,24)+eq(n,120)+eq(n,242)',scale=672:384,tile=3x2" -frames:v 1 $S/$c.png 2>> $M/console.err
done
mark stills
V=del $P/t1745/lines1745.sh $PICS; mark lines-del
for c in $PICS; do
  [ -s $M/bg-one-$c.jsonl ] || { $CPU $PY -I $P/t990/bgstab.py --one $E/$c.mp4 --out $M/bg-one-$c.tmp > $M/bg-one-$c.log 2>&1 && mv $M/bg-one-$c.tmp $M/bg-one-$c.jsonl; }
done
mark cam
echo "CHAIN-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
