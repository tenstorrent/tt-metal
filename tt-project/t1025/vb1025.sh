#!/bin/bash
# vb1025.sh <stream>: one scoring stream in one of blx04's 4 scoring places (fasth3-score --py t979/vbbatch979.py, 3
# clips a turn; it skips a log another stream holds or that has its VB line). Scores the three fast dimensions of every
# clip of this task that lacks a score, the text cells first (their verdicts wait on imaging quality), until the
# chain's last marker (done_u4) is there and nothing is left. Logs: data/t1025/post/vb/<cell>/<arm>_s<seed>.log.
# Exit 0 = nothing left, 3 = gave up (3 h, or 30 turns in a row scored nothing).
# Launch: ttp detach vb1025-<stream> --idle-ok "waits on scoring places" -- bash tt-project/t1025/vb1025.sh <stream>
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; H=$G/tt-project/harness/bin
D=/home/smarton/fasth3/data/t1025; O=$D/out-land-9cf21b09f31b; V=$D/post/vb
DIMS=subject_consistency,background_consistency,imaging_quality
END=$(($(date +%s) + 3 * 3600)); l=$V/list.$1.txt; i=0; idle=0
mkdir -p $V
while [ "$(date +%s)" -lt $END ]; do
  : > $l
  for c in t2va-mystic-t2v-10s-8 t2va-mystic-t2v-10s-4 t2va-mystic-i2v-10s-4 t2va-mystic-i2v-10s-8 t2va-mystic-i2v-6s-8; do
    mkdir -p $V/$c
    for f in $O/$c/*_s*.mp4; do
      [ -e "$f" ] || continue
      b=$(basename $f .mp4)
      grep -q '^VB ' $V/$c/$b.log 2> /dev/null || echo "$f $c-$b $DIMS $V/$c/$b.log" >> $l
    done
  done
  if [ ! -s $l ]; then
    [ -e $O/done_u4 ] && exit 0
    sleep 60; continue
  fi
  $H/fasth3-score --py $G/tt-project/t979/vbbatch979.py $l --max 3 > $V/stream$1.$i.log 2>&1
  if grep -q ' [1-9][0-9]* clip(s) scored' $V/stream$1.$i.log; then idle=0; else
    idle=$((idle + 1)); [ $idle -lt 30 ] || { echo "stream $1: 30 turns scored nothing: $(tail -1 $V/stream$1.$i.log)"; exit 3; }
    sleep 60
  fi
  i=$((i + 1))
done
exit 3
