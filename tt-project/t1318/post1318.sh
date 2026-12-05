#!/bin/bash
# t1318: after the render jobs, on the CPU (through fasth3-cpu: one process, 4 threads, nice 19, CPUs 16-23):
#   post1318.sh cells <cell> ...   measure these cells (exports, rows, pair videos, sheets, the one pass sharpened as served)
#   post1318.sh all                every cell (rows already made are kept), then first.py's and perframe.py's own lines on the exports,
#                                  then the warm-up clips' lossless frames are removed (no row needs them)
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1318
X=/home/smarton/fasth3/private/two-pass-shapes/three-seeds
mode=$1; shift
if [ "$mode" = cells ]; then
    "$CPU" "$PY" -I $T/t1318/measure1318.py measure "$@" >> $D/measure.log 2>&1
    rc=$?; echo "post1318: measure $* rc $rc"; tail -n 3 $D/measure.log | cut -c1-300
    exit $rc
fi
[ "$mode" = all ] || { echo "post1318: cells <cell> ... | all"; exit 2; }
"$CPU" "$PY" -I $T/t1318/measure1318.py measure >> $D/measure.log 2>&1
rc=$?; echo "post1318: measure rc $rc"; tail -n 3 $D/measure.log | cut -c1-300
[ $rc = 0 ] || exit $rc
if grep -q MISSING $D/measure.log; then echo "post1318: a pair is missing: see $D/measure.log"; fi
"$CPU" "$PY" -I /home/smarton/chat-run/first.py $X/clips/erosmax-*.mp4 > $X/first.txt 2> $D/first.err
echo "post1318: first.py rc $? ($(wc -l < $X/first.txt) lines)"
# the chat's own detail measure (perframe.py as fixed at 02:50 PST 12-05: Y plane read as stored), every arm in one run
{ sha256sum /home/smarton/chat-run/perframe.py /home/smarton/chat-run/first.py
  for s in 768x1344 768x768; do
      "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py $D/frames/ex4-first-$s.png $X/clips/erosmax-*s-$s-*.mp4
  done; } > $X/perframe.txt.tmp 2> $D/perframe.err
echo "post1318: perframe.py rc $? ($(wc -l < $X/perframe.txt.tmp) lines)"; mv $X/perframe.txt.tmp $X/perframe.txt
rm -f $D/out/v1t/*-w.yuv
echo "post1318: done"
