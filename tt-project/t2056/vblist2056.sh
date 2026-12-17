#!/bin/bash
# Task 2056: WRITES the clip list of one model for `fasth3-score --list` (PASSLINE.md line 8). It scores nothing.
#   bash vblist2056.sh <flash|lx|hf>   -> /home/smarton/fasth3/data/t2056/read/<model>/vb.list (path printed)
# One line a clip: <clip.mp4> <tag> <dims> <log file>; tag t2056-<model>-<arm>-s<seed> (judge2056.py reads the arm
# and the seed from it); the `VB {json}` lines land in <read>/vb/<arm>-s<seed>.log.
# After scoring: cat <read>/vb/*.log > one file, then judge2056.py <model> --vbench <that file>.
# Exit 0 with all six clips listed; exit 3 when a clip is not there (the list holds the clips that are).
set -u
MODEL=${1:?usage: vblist2056.sh <flash|lx|hf>}
case "$MODEL" in flash | lx | hf) ;; *) echo "vblist2056.sh: model $MODEL is not flash, lx or hf" >&2; exit 2 ;; esac
OUT=${T2056_OUT:-/home/smarton/fasth3/data/t2056/out/$MODEL}
READ=${T2056_READ:-/home/smarton/fasth3/data/t2056/read/$MODEL}
DIMS=subject_consistency,background_consistency,motion_smoothness
mkdir -p "$READ/vb" || exit 2
LIST=$READ/vb.list
: > "$LIST.part"
GONE=""
for s in 42 43 44; do
  for arm in srv ov32; do
    clip=$OUT/clip-$arm-s$s.mp4
    if [ -s "$clip" ]; then
      echo "$clip t2056-$MODEL-$arm-s$s $DIMS $READ/vb/$arm-s$s.log" >> "$LIST.part"
    else
      GONE="$GONE $arm-s$s"
    fi
  done
done
mv "$LIST.part" "$LIST"
echo "$LIST"
if [ -n "$GONE" ]; then
  echo "vblist2056.sh: no clip for$GONE under $OUT: $(wc -l < "$LIST") of 6 listed" >&2
  exit 3
fi
