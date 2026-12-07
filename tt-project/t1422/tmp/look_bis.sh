#!/bin/bash
# t1422: one-switch arms beside S (as served) and O (every speed default off): 3x crops of leaves and sign,
# 2x fur, and diff-mean stills (frames 24-96). usage: look_bis.sh TAG ARM [ARM...]   e.g. look_bis.sh bis1 bv bs
# rows of every sheet: S, the arms in the order given, O. One fasth3-cpu process at a time.
ROOT=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/private/fast-vs-full; C=$R/clips
TAG=$1; shift
look() { "$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" -I "$ROOT/tt-project/t1422/look1422.py" "$@"; }
for s in 44 42 43; do
  raw="$C/srv-ex4fl-10-f4-eu-s$s-raw.mp4"; dif="$C/srv-ex4fl-10-f4-eu-s$s-diff.mp4"
  for a in "$@"; do raw="$raw $C/$a-ex4fl-10-f4-eu-s$s-raw.mp4"; dif="$dif $C/$a-ex4fl-10-f4-eu-s$s-diff.mp4"; done
  raw="$raw $C/off-ex4fl-10-f4-eu-s$s-raw.mp4"; dif="$dif $C/off-ex4fl-10-f4-eu-s$s-diff.mp4"
  echo "== seed $s leaves (rows S, $*, O; frames 24, 120, 200)"
  look frames "$R/crops/leaves-$TAG-s$s.jpg" 24,120,200 0,270,192,192 3 $raw || exit 1
  echo "== seed $s sign (rows S, $*, O; frames 24, 120, 200)"
  look frames "$R/crops/sign-$TAG-s$s.jpg" 24,120,200 1150,300,192,192 3 $raw || exit 1
  echo "== seed $s fur (rows S, $*, O; frames 8, 24, 120)"
  look frames "$R/crops/fur-$TAG-s$s.jpg" 8,24,120 100,330,320,240 2 $raw || exit 1
  echo "== seed $s diff mean 24-96 (S, $*, O)"
  look mean "$R/crops/diffmean-$TAG-s$s.jpg" 24 96 $dif || exit 1
done
echo done
