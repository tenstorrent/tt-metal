#!/bin/bash
# task 1420: the mechanical part of reading one finished seed, for the run the probe woke (prints under 8 KB).
#   tt-project/t1420/read1420.sh SEED BOX [POSTDIR]     from the project root; POSTDIR defaults to post-BOX-sSEED
# It checks the run log (noise equal lines, forwards, decode), prints the rows and pass lines (rows1420.py), reads the
# frames before the encode (more1420.py), builds the two look sheets (2x crops; difference frames 30/60/96) and writes
# the VBench list. It starts nothing detached and judges nothing: P4 (the look) and the verdict are the reader's.
set -u
S=${1:?seed}; A=${2:?box}
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; D=/home/smarton/fasth3/data/t1420
REF=$D/ref-$A-s$S; P=${3:-$D/post-$A-s$S}; T=/home/smarton/fasth3/data/t1419; L=$D/look-s$S; M=$D/more-s$S
CPU=$R/tt-project/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
[ -e $P/DONE ] || { echo "read1420: no $P/DONE"; exit 1; }
mkdir -p $L $M $D/vb
echo "== run log $REF/run.log"
grep -n -iE 'threads, prompt|noise (condition|video|audio):|read back|replay|kept|forward [0-9]+: [0-9.]+ min|final video latents|decoded in|pipeline call done|lossless frames' $REF/run.log | sed -E 's/; memory .*//; s/; x \(.*//' | cut -c1-250 | head -n 30
echo "== files: frames $(ls $REF/frames 2> /dev/null | wc -l), forward files $(ls $REF/forward0*.pt 2> /dev/null | wc -l), final-latents.pt file sha256 $(sha256sum $REF/final-latents.pt 2> /dev/null | cut -c1-16)"
echo "== export"; grep -m 2 -iE 'x264|export' $P/FILES.txt | cut -c1-260
/usr/bin/ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames,bit_rate,has_b_frames -of csv=p=0 $P/ref-s$S.mp4 | head -n 1
echo "== rows"; python3 -I $E/rows1420.py $P 2>&1 | cut -c1-330 | head -n 14
echo "== frames before the encode (more1420.py)"
if [ ! -s $M/more.txt ]; then
  args=""; for a in hfs hfo hfm hfv; do f=$T/out/$a/$a-ex4s-n107-f8-a-s$S.yuv; [ -r $f ] && args="$args $a=$f"; done
  $CPU $PY -I $E/more1420.py $M/more.json $REF/frames $args > $M/more.txt 2> $M/more.err || echo "more1420 failed: $(tail -n 2 $M/more.err | cut -c1-200)"
fi
head -c 1800 $M/more.txt | cut -c1-200
echo "== sheets"
if [ ! -s $L/crops-sheet-ref-s-o-m-v.png ]; then
  in=""; n=0; for a in ref hfs hfo hfm hfv; do [ -r $P/crops-$a-s$S.png ] && { in="$in -i $P/crops-$a-s$S.png"; n=$((n + 1)); }; done
  $CPU /usr/bin/ffmpeg -v error -y $in -filter_complex "vstack=inputs=$n" -frames:v 1 $L/crops-sheet-ref-s-o-m-v.png < /dev/null || echo "crops sheet failed"
fi
if [ ! -s $L/diff-sheet-ref-s-o-m-v.png ]; then
  in=""; n=0
  for a in ref hfs hfo hfm hfv; do
    [ -r $P/diff-$a-s$S.mp4 ] || continue
    $CPU /usr/bin/ffmpeg -v error -y -i $P/diff-$a-s$S.mp4 -vf "select='eq(n,30)+eq(n,60)+eq(n,96)',scale=640:-2,tile=3x1" -vsync 0 -frames:v 1 $L/drow-$a.png < /dev/null && { in="$in -i $L/drow-$a.png"; n=$((n + 1)); }
  done
  $CPU /usr/bin/ffmpeg -v error -y $in -filter_complex "vstack=inputs=$n" -frames:v 1 $L/diff-sheet-ref-s-o-m-v.png < /dev/null || echo "diff sheet failed"
  rm -f $L/drow-*.png
fi
ls -l $L | tail -n +2 | awk '{print $5, $9}' | head -n 6
V=$D/vb/list-s$S.txt
if [ ! -s $V ]; then
  for row in "ref $P/ref-s$S.mp4" "hfs $T/post/clips/hfs-ex4s-n107-f8-a-s$S-raw.mp4"; do
    set -- $row; [ -r "$2" ] || { echo "vb list: missing $2"; continue; }
    echo "$2 t1420-$1-s$S subject_consistency,background_consistency,imaging_quality $D/vb/$1-s$S-fast.log" >> $V
    echo "$2 t1420-$1-s$S-ms motion_smoothness $D/vb/$1-s$S-ms.log" >> $V
  done
fi
echo "== VBench list $V ($(wc -l < $V) rows); start: ttp detach vb1420-s$S --idle-ok \"waits its turn on blx04's 4 scoring places\" -- tt-project/harness/bin/fasth3-score --local --list $V"
for f in $D/vb/*-s$S-*.log; do [ -e "$f" ] && grep -m 1 '^VB ' $f | cut -c1-300; done
