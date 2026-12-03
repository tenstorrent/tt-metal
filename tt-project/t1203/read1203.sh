#!/bin/bash
# read1203.sh lx|er|cmp: the join readings of chain4/RULE.txt with measure1203.py (task #1203). lx = the LightX2V chain
# (label lxhc), er = the h3-10eros chain (label erd). Four readings per chain: lossless frames as rendered (raw), lossless
# with serving's frame-0 pin done on the CPU (pin), the served encode of each (x264: the rule's reading; pin-x264: nearest to
# what a stream viewer gets). cmp: the rule's (a)-(e) for each reading into TABLE.txt, and the plots.
# Run through harness/bin/fasth3-cpu.
set -e
P=/home/smarton/fasth3/tt-metal/python_env/bin/python; M=/home/smarton/fasth3/tt-metal/tt-project/t1203/measure1203.py
R=/home/smarton/fasth3/data/t1203; X=/home/smarton/fasth3/private/lightx2v-served/chain4; T=ex4s-n243-f4-e-s44
mkdir -p $X/read $X/stills $X/diff
if [ "$1" = cmp ]; then
  for v in raw pin x264 pin-x264; do echo "== reading: $v"; $P -I $M compare $X/read/lx-$v.json $X/read/er-$v.json; echo; done > $X/TABLE.txt
  $P -I $M plot $X/joins-raw.png $X/read/lx-raw.json $X/read/er-raw.json
  $P -I $M plot $X/joins-pin-x264.png $X/read/lx-pin-x264.json $X/read/er-pin-x264.json
  cat $X/TABLE.txt; exit 0
fi
case "$1" in lx) L=lxhc;; er) L=erd;; *) echo "usage: read1203.sh lx|er|cmp"; exit 2;; esac
Y=; for k in 1 2 3 4; do Y="$Y $R/out/$L/$L-$T-k$k.yuv"; done
[ -e $X/$1-chain4.mp4 ] || bash $(dirname $M)/export1203.sh $X/$1-chain4.mp4 $Y
$P -I $M read $1-raw $X/read/$1-raw.json --yuv $Y > $X/read/$1-raw.txt
$P -I $M read $1-pin $X/read/$1-pin.json --yuv $Y --pin > $X/read/$1-pin.txt
$P -I $M read $1-x264 $X/read/$1-x264.json --mp4 $X/$1-chain4.mp4 > $X/read/$1-x264.txt
$P -I $M export $X/$1-chain4-pin.mp4 --yuv $Y --pin
$P -I $M read $1-pin-x264 $X/read/$1-pin-x264.json --mp4 $X/$1-chain4-pin.mp4 > $X/read/$1-pin-x264.txt
$P -I $M stills $1-raw $X/stills --yuv $Y
$P -I $M stills $1-pin $X/stills --yuv $Y --pin
$P -I $M diffvid $1-raw $X/diff --yuv $Y
$P -I $M diffvid $1-pin $X/diff --yuv $Y --pin
touch $X/read/$1.done
echo "read1203 $1 done"
