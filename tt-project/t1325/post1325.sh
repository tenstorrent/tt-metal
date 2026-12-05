#!/bin/bash
# t1325: CPU only, one process at a time through fasth3-cpu (4 threads, nice 19, CPUs 16-23). Renders nothing.
#   1. measure1325.py check, export: the 24 two-pass clips sharpened like task 1318's one-pass arm, rows, pair videos
#   2. measure1325.py still: still-pixel luma beside the whole frame (24 rows x 4 clips, 18 one-seed ErosMax pairs)
#   3. the chat's own perframe.py and bands.py (read only, -I) on the exports; each tool's sha256 at the top of its file
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
D18=/home/smarton/fasth3/data/t1318
X18=/home/smarton/fasth3/private/two-pass-shapes/three-seeds
X1=/home/smarton/fasth3/private/two-pass-shapes/clips
P1=/home/smarton/fasth3/data/t1253/frames
O=/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export
mkdir -p $O/clips $O/rows $O/tmp
"$CPU" "$PY" -I $T/t1325/measure1325.py check >> $O/measure.log 2>&1
echo "post1325: check rc $? $(tail -n 1 $O/measure.log | cut -c1-200)"
"$CPU" "$PY" -I $T/t1325/measure1325.py export >> $O/measure.log 2>&1
rc=$?; echo "post1325: export rc $rc"; tail -n 2 $O/measure.log | cut -c1-300
[ $rc = 0 ] || exit $rc
"$CPU" "$PY" -I $T/t1325/measure1325.py still >> $O/measure.log 2>&1
rc=$?; echo "post1325: still rc $rc"; tail -n 1 $O/measure.log | cut -c1-300
[ $rc = 0 ] || exit $rc
# perframe.py: both sharpened arms in one run (the plain arms are in task 1318's perframe.txt, same tool sha256)
{ sha256sum /home/smarton/chat-run/perframe.py
  for s in 768x1344 768x768; do
      "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py $D18/frames/ex4-first-$s.png $X18/clips/erosmax-*s-$s-one-pass-f6-sharp-s4?.mp4 $O/clips/erosmax-*s-$s-two-pass-f8-sharp-s4?.mp4
  done; } > $O/tmp/perframe-sharp.txt 2> $O/perframe.err
echo "post1325: perframe.py sharpened arms rc $? ($(wc -l < $O/tmp/perframe-sharp.txt) lines)"; mv $O/tmp/perframe-sharp.txt $O/perframe-sharp.txt
# bands.py: all four arms of the 24 rows
{ sha256sum /home/smarton/chat-run/bands.py
  for s in 768x1344 768x768; do
      "$CPU" "$PY" -I /home/smarton/chat-run/bands.py $D18/frames/ex4-first-$s.png $X18/clips/erosmax-*s-$s-one-pass-f6-s4?.mp4 $X18/clips/erosmax-*s-$s-two-pass-f8-s4?.mp4 $X18/clips/erosmax-*s-$s-one-pass-f6-sharp-s4?.mp4 $O/clips/erosmax-*s-$s-two-pass-f8-sharp-s4?.mp4
  done; } > $O/tmp/bands.txt 2> $O/bands.err
echo "post1325: bands.py rc $? ($(wc -l < $O/tmp/bands.txt) lines)"; mv $O/tmp/bands.txt $O/bands.txt
# perframe.py on the one-seed table's ErosMax pairs (seed 44), each size with its own start picture
{ sha256sum /home/smarton/chat-run/perframe.py
  for s in 1344x768 768x1344 768x768; do
      "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py $P1/ex4-first-$s.png $X1/erosmax-*s-$s-one-pass-f6-s44.mp4 $X1/erosmax-*s-$s-two-pass-f8-s44.mp4
  done; } > $O/tmp/perframe-oneseed.txt 2> $O/perframe-oneseed.err
echo "post1325: perframe.py one-seed table rc $? ($(wc -l < $O/tmp/perframe-oneseed.txt) lines)"; mv $O/tmp/perframe-oneseed.txt $O/perframe-oneseed.txt
rmdir $O/tmp 2>/dev/null
echo "post1325: done"
