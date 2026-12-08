#!/bin/bash
# guard1487.sh: the guard read of form prb (RULE.txt, lines G-a to G-e) on each clip. CPU only: run it
# through harness/bin/fasth3-cpu. Reads raw exports at hand, writes a0 and prb frames under data/t1487, posts their
# rows (rule1449.py) under private/erosmax-colour/t1487/<scene> and removes the frames again.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
F=/home/smarton/fasth3; SRC=$F/data/t1487; X=${GUARD_X:-$F/private/erosmax-colour/t1487}
mkdir -p $SRC $X
guard_clip() {  # <scene> <name> <mp4> <record> <start picture, or - for the clip's own frame 0> [prb only]
  local sc=$1 n=$2 mp4=$3 rec=$4 pic=$5 only=$6 x=$X/$1
  [ -e $x/ramp/$n.done ] && return 0
  mkdir -p $x/ramp
  if [ "$pic" = - ]; then
    pic=$x/ramp/$n-frame0.png
    ffmpeg -v error -y -i $mp4 -frames:v 1 $pic
  fi
  $PY -I $D/ramp1487.py guard $n $mp4 $rec $SRC $x/ramp/$n.json
  local ids="$n.a0"
  [ -n "$only" ] && ids=""
  [ -e $SRC/$n.prb.yuv ] && ids="$ids $n.prb"
  [ -n "$ids" ] && T1449_X=$x T1449_PIC=$pic $PY -I $D/rule1449.py post $SRC $ids
  rm -f $SRC/$n.a0.yuv $SRC/$n.prb.yuv
  touch $x/ramp/$n.done
}
P=$F/private; DT=$F/data
for s in 44 42 43; do
  guard_clip ex2 v1tp-ex2s-10-f8-2p-s$s $P/head-dip/t1459/clips/v1tp-ex2s-10-f8-2p-s$s.mp4 $DT/t1459/out/v1tp/v1tp-ex2s-10-f8-2p-s$s.json $DT/t1449/frames/ex2-first.png
done
guard_clip ex2 v1te-ex2s-10-f8-2p-s44 $DT/t1360/x/v1te-ex2s-10-f8-2p-s44.t1280.esrv.mp4 $DT/t1280/out/v1te/v1te-ex2s-10-f8-2p-s44.json $DT/t1449/frames/ex2-first.png
guard_clip ex1 v1tf-ex1s-10-f8-2p-s44 $DT/t1360/x/v1tf-ex1s-10-f8-2p-s44.t1236.esrv.mp4 $DT/t1236/out/v1tf/v1tf-ex1s-10-f8-2p-s44.json $DT/t1449/frames/ex1-first.png
for s in 44 42 43; do
  guard_clip ex4 v1th-ex4s-10-f8-2p-s$s $P/erosmax-colour/t1449/clips/v1th-ex4s-10-f8-2p-s$s.mp4 $DT/t1449/out/v1th/v1th-ex4s-10-f8-2p-s$s.json $DT/t1449/frames/ex4-first.png prb
done
guard_clip fat-s44 srv-fat-10-f8r3-2p-s44 $P/fast-vs-full/headturn/face/clips/srv-fat-10-f8r3-2p-s44-raw.mp4 $DT/t1448/out/srv/srv-fat-10-f8r3-2p-s44.json -
for s in 44 42 43; do
  guard_clip mot-s$s srv-mot-10-f8-2p-s$s $P/fast-vs-full/clips/srv-mot-10-f8-2p-s$s-raw.mp4 $DT/t1422/out/srv/srv-mot-10-f8-2p-s$s.json -
done
for c in 10-768x1344 10-768x768 5-1344x768 15-1344x768 5-768x1344 15-768x768; do
  n=v1t-ex4s-$c-f8-2p-s44
  [ -e $X/shapes/$n.json ] || $PY -I $D/ramp1487.py info $n $DT/t1253/tmp/$n.v.mp4 $X/shapes/$n.json
done
echo "GUARD DONE"
