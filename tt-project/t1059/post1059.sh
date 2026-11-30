#!/bin/bash
# t1059: the CPU step after a label's job. For each kept clip: the start noise copied to the shared noise folder,
# a frame-100 still with a 100 px grid (to place the fur and shelf-edge windows before any measure is read), and
# the whole-clip measures (finenoise.py tex_ratio, bandnoise.py whole frame) on the three exports.
#   fasth3-cpu bash post1059.sh <commit 12> <label>      (a rerun skips what is done)
S=${1:?commit}; L=${2:?label}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; C=/home/smarton/chat-run; R=/home/smarton/fasth3/data/t1059
D=$(cd "$(dirname "$0")" && pwd); O=$R/out/$S-$L; N=/home/smarton/fasth3/private/fine-noise/noise
mkdir -p $R/meas/stills $N; cd $R/meas || exit 3
for f in $O/noise/*; do [ -e "$f" ] || continue; b=$(basename $f)
  if [ -e $N/$b ]; then cmp -s $f $N/$b || { case $b in *.json) ;; *) echo "noise differs between labels: $b ($L)" | tee -a noise-differs.txt;; esac; }
  else cp -p $f $N/$b.tmp && mv $N/$b.tmp $N/$b; fi
done
rc=0
for f in $O/*-c4-s4?.mp4; do [ -e "$f" ] || continue; n=$(basename $f .mp4)
  [ -e stills/$n-f100.png ] || $PY -I $D/still1059.py $O/lossless/$n.mp4 stills/$n-f100.png >> post.log 2>&1 || rc=4
  for e in lossless v1 crf17; do
    case $e in lossless) F=$O/lossless/$n.mp4;; v1) F=$O/$n.mp4;; crf17) F=$O/crf17/$n.mp4;; esac
    [ -r $F ] || { echo "missing $F" >> post.log; rc=5; continue; }
    [ -s $n.$e.tex.json ] || { $PY -I $C/finenoise.py $F > $n.$e.tex.json.tmp 2>> post.log && mv $n.$e.tex.json.tmp $n.$e.tex.json || rc=6; }
    [ -s $n.$e.band-whole.json ] || { $PY -I $C/bandnoise.py $F > $n.$e.band-whole.json.tmp 2>> post.log && mv $n.$e.band-whole.json.tmp $n.$e.band-whole.json || rc=7; }
  done
done
echo $rc > post-$L.done
exit $rc
