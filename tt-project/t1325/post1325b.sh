#!/bin/bash
# t1325, second chain: the chat's tools changed at 05:09:34 PST 12-05 (a 16-pixel margin; perframe.py 918e87ff..., bands.py
# e0f68d66...), after task 1318's perframe.txt (b0b87a0e...). So that all four arms come from one version of the tool:
#   1. perframe.py as it stands on the 48 plain clips of task 1318      -> perframe-plain.txt
#   2. the same tool with frame 106 printed (pf106.py) on the 4 s clips -> perframe-4s-f106.txt, perframe-oneseed-4s-f106.txt
#   3. bands.py on the 72 clips of 121 frames or more (it raises on shorter clips) -> bands.txt
#   4. crops1325.py: the hair window of both sharpened arms
# CPU only, one process at a time through fasth3-cpu. Renders nothing; reads the tools, never writes them.
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
TOOL=/home/smarton/chat-run
D18=/home/smarton/fasth3/data/t1318
X18=/home/smarton/fasth3/private/two-pass-shapes/three-seeds
X1=/home/smarton/fasth3/private/two-pass-shapes/clips
P1=/home/smarton/fasth3/data/t1253/frames
O=/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export
mkdir -p $O/tmp2
{ sha256sum $TOOL/perframe.py
  for s in 768x1344 768x768; do
      "$CPU" "$PY" -I $TOOL/perframe.py $D18/frames/ex4-first-$s.png $X18/clips/erosmax-*s-$s-one-pass-f6-s4?.mp4 $X18/clips/erosmax-*s-$s-two-pass-f8-s4?.mp4
  done; } > $O/tmp2/perframe-plain.txt 2> $O/perframe-plain.err
echo "post1325b: perframe.py plain arms rc $? ($(wc -l < $O/tmp2/perframe-plain.txt) lines)"; mv $O/tmp2/perframe-plain.txt $O/perframe-plain.txt
{ sha256sum $TOOL/perframe.py
  for s in 768x1344 768x768; do
      "$CPU" "$PY" -I $T/t1325/pf106.py $D18/frames/ex4-first-$s.png $X18/clips/erosmax-4s-$s-one-pass-f6-s4?.mp4 $X18/clips/erosmax-4s-$s-two-pass-f8-s4?.mp4 $X18/clips/erosmax-4s-$s-one-pass-f6-sharp-s4?.mp4 $O/clips/erosmax-4s-$s-two-pass-f8-sharp-s4?.mp4
  done; } > $O/tmp2/perframe-4s-f106.txt 2> $O/perframe-4s-f106.err
echo "post1325b: frame 106, three seeds rc $? ($(wc -l < $O/tmp2/perframe-4s-f106.txt) lines)"; mv $O/tmp2/perframe-4s-f106.txt $O/perframe-4s-f106.txt
{ sha256sum $TOOL/perframe.py
  for s in 1344x768 768x1344 768x768; do
      "$CPU" "$PY" -I $T/t1325/pf106.py $P1/ex4-first-$s.png $X1/erosmax-4s-$s-one-pass-f6-s44.mp4 $X1/erosmax-4s-$s-two-pass-f8-s44.mp4
  done; } > $O/tmp2/perframe-oneseed-4s-f106.txt 2>> $O/perframe-4s-f106.err
echo "post1325b: frame 106, one seed rc $? ($(wc -l < $O/tmp2/perframe-oneseed-4s-f106.txt) lines)"; mv $O/tmp2/perframe-oneseed-4s-f106.txt $O/perframe-oneseed-4s-f106.txt
[ -e $O/bands.txt ] && mv $O/bands.txt $O/bands-first-run-stopped-at-4s.txt
{ sha256sum $TOOL/bands.py
  "$CPU" "$PY" -I $TOOL/bands.py $D18/frames/ex4-first-768x1344.png $X18/clips/erosmax-{5,6,8}s-768x1344-{one-pass-f6,two-pass-f8,one-pass-f6-sharp}-s4?.mp4 $O/clips/erosmax-{5,6,8}s-768x1344-two-pass-f8-sharp-s4?.mp4
  "$CPU" "$PY" -I $TOOL/bands.py $D18/frames/ex4-first-768x768.png $X18/clips/erosmax-{8,10,15}s-768x768-{one-pass-f6,two-pass-f8,one-pass-f6-sharp}-s4?.mp4 $O/clips/erosmax-{8,10,15}s-768x768-two-pass-f8-sharp-s4?.mp4
} > $O/tmp2/bands.txt 2> $O/bands-rerun.err
echo "post1325b: bands.py rc $? ($(wc -l < $O/tmp2/bands.txt) lines)"; mv $O/tmp2/bands.txt $O/bands.txt
"$CPU" "$PY" -I $T/t1325/crops1325.py >> $O/measure.log 2>&1
echo "post1325b: crops rc $? $(tail -n 1 $O/measure.log | cut -c1-200)"
rmdir $O/tmp2 2>/dev/null
echo "post1325b: done"
