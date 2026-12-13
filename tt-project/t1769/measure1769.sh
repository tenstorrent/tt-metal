#!/bin/bash
# Task 1769: the luma rows of the stage frames with task 1712's measure unchanged (t1712/ruleA1712.sh: one x264 encode
# of lossless frames, dark.py; t1712/tmp/lines2dp.py: the B1 arithmetic). The job keeps frames 0, 8, 24, 120 of each
# stage; mkred1769.py puts them at their own indexes of a 121-frame clip. Low-res frames (stage b) are scaled to
# 1344x768 bicubic before the read (RULE.md).
#   measure1769.sh val      the method's proof: the same 4 frames of task 1741's own lossless clips, seeds 44 and 42
#   measure1769.sh stages   every frames/*.f4.npy of the job
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/luma-stages
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
F=$D/out/em-a1769/frames; V=/home/smarton/fasth3/data/t1741/out/em-a1741/frames
L=${1:-}; R=$D/outA/$L/frames; clips=()
red() {  # <source> <clip> [WxH]
  sz=$($CPU $PY $P/t1769/mkred1769.py $1 $R/$2.raw.yuv ${3:-} | tee -a $D/measures/$L.red.txt | tail -n 1)
  if [ "$sz" = 1344x768 ]; then mv $R/$2.raw.yuv $R/$2.yuv
  else $CPU ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s $sz -r 24 -i $R/$2.raw.yuv \
      -vf scale=1344:768:flags=bicubic -f rawvideo -pix_fmt yuv420p $R/$2.yuv && rm -f $R/$2.raw.yuv; fi
  echo "$2 from $1 ($sz)" >> $D/measures/$L.red.txt; clips+=($2)
}
case $L in val|stages) ;; *) echo "measure1769.sh val | stages"; exit 2 ;; esac
mkdir -p $R $D/measures $D/enc; rm -f $D/measures/$L.rule.txt $D/measures/$L.red.txt $D/enc/em-ex4s-$L-*.mp4
if [ $L = val ]; then
  for s in 44 42; do red $V/em-ex4s-10-f8r3-2p-s$s.yuv em-ex4s-val-d-s$s 1344x768; done
else
  for f in $F/*.f4.npy; do
    b=$(basename $f .f4.npy); n=${b%.*}; tag=${b##*.}
    s=$(echo $n | grep -o 's[0-9]*$'); [ -n "$s" ] || s=s44   # the picture row has no seed: filed under s44
    red $f em-ex4s-stages-$tag-$s
  done
fi
A1712_D=$D bash $P/t1712/ruleA1712.sh $L "${clips[@]}"
$PY $P/t1712/tmp/lines2dp.py $D/measures/$L.rule.txt > $D/measures/$L.lines.txt 2>&1
rm -f $R/*.yuv
echo "MEASURE-END $L $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"; grep -a "seed \|^==" $D/measures/$L.lines.txt | cut -c1-150
