#!/bin/bash
# t1110: the device control's cells -> the export every measure reads, the strip and the bgkept line.
#   post1110.sh [cell...]     default: every cell with an .ok file. A finished step is skipped.
#   T1110_ARM=turbo: the Turbo control's cells (dev-turbo/, clips named dev-turbo-dense-<cell>). T1110_DROP_YUV_MB=N:
#   a cell's lossless frames over N MB are removed once its clip, strip and bgkept line exist (the data folder's cap).
# The export is the spec's (x264 veryfast crf 17 yuv420p, bt709 tags, 24 fps, no sharpen) from the job's lossless
# yuv420 frames, one encode. Every step runs under fasth3-cpu.
set -u
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; DEV=/home/smarton/fasth3/data/t1110/dev
ARM=${T1110_ARM:-mystic025}; [ $ARM = mystic025 ] || DEV=$DEV-$ARM
OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference
CPU=$R/tt-project/harness/bin/fasth3-cpu; PY=$R/python_env/bin/python
# One turn: the whole script runs as one fasth3-cpu call (one wait for the reference's current step, at most one
# forward, instead of one wait a step: 27 steps behind 36-minute forwards would end after the reference itself).
if [ -z "${T1110_IN_TURN:-}" ]; then T1110_IN_TURN=1 exec $CPU bash $0 "$@"; fi
CPU=
export PYTHONDONTWRITEBYTECODE=1
cd $R
mkdir -p $OUT/clips $OUT/strips
cells=${*:-$(ls $DEV | sed -n 's/\.ok$//p')}
for c in $cells; do
  clip=$OUT/clips/dev-$ARM-dense-$c.mp4; strip=$OUT/strips/dev-$ARM-dense-$c.png
  [ -s $DEV/$c.yuv ] || [ -s $clip ] || { echo "$c: no yuv frames"; continue; }
  len=${c%%-*}; rest=${c#*-}; size=${rest%%-*}; w=${size%x*}; h=${size#*x}
  case $len in 10s) f=243 ;; 8s) f=192 ;; 6s) f=158 ;; 4s) f=107 ;; *) echo "$c: length?"; continue ;; esac
  [ -s $clip ] || $CPU $PY $D/ref1110.py mp4 --pr /home/smarton/fasth3/data/t1029/src/diffusers-pr14355 \
    --tree /home/smarton/fasth3/data/t1110/tree-2c54fa19e0ee --yuv $DEV/$c.yuv --frames $f --width $w --height $h --out $clip
  [ -s $clip ] || { echo "$c: export failed"; continue; }
  [ -s $strip ] || $CPU bash $D/strip1110.sh $clip $strip $(( w < 672 ? w : 672 ))
  grep -q "\"$(basename $clip)\"" $OUT/bgkept.jsonl 2>/dev/null || $CPU $PY -I $D/bgkept.py $clip >> $OUT/bgkept.jsonl
  grep "\"$(basename $clip)\"" $OUT/bgkept.jsonl | tail -1
  if [ -n "${T1110_DROP_YUV_MB:-}" ] && [ -s $clip ] && [ -s $strip ] && grep -q "\"$(basename $clip)\"" $OUT/bgkept.jsonl \
    && [ -n "$(find $DEV/$c.yuv -size +${T1110_DROP_YUV_MB}M 2>/dev/null)" ]; then rm -f $DEV/$c.yuv; echo "$c: lossless frames removed"; fi
done
