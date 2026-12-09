#!/bin/bash
# Project host side: the lean copy of one label's clips from the lane box. A whole label folder is gigabytes over a
# slow link, so only what the tables read is copied: the records and logs, then for each clip prefix named the three
# timed clips (seeds 44 42 43): the export, the denoised latent, the sound and the lossless frames, the frames packed
# with zstd on the box and checked by sha256 against the box's file. Warm-up clips are not copied.
# Usage: [T1633_CASE=mos-n243-f6-t] fetch1633.sh <label> [<clip prefix>...]   (no prefix: the records only)
# T1633_SEEDS="44" names the seeds (default: 44 42 43); T1633_CANVAS=c1536x672 the clips of a plan token with that
# canvas suffix (<prefix>-<case>-s<seed>-c1536x672; their fitted pictures <clip>.start.png, .last.png come with the records).
set -uo pipefail
BOX=${T1633_BOX:-yyz2-d30u08}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}; D=${T1633_ROOT:-/home/smarton/fasth3/data/t1633}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
fetch_say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
l=$1; shift; mkdir -p $D/out/$l/frames; rc=0
rsync -a -e "$SSH" --exclude '*.tmp*' --exclude 'frames/' --exclude 'noise/' --exclude '*.rows.npy' --exclude '*.mp4' \
  $BOX:$T/out/$l/ $D/out/$l/ || { fetch_say "fetch $l: records rc=$?"; rc=1; }
for p in "$@"; do
  for s in ${T1633_SEEDS:-44 42 43}; do
    c=$p-${T1633_CASE:-ex4s-n243-f6-e}-s$s${T1633_CANVAS:+-$T1633_CANVAS}; y=$D/out/$l/frames/$c.yuv
    rsync -a -e "$SSH" $BOX:$T/out/$l/$c.mp4 $BOX:$T/out/$l/$c.rows.npy $D/out/$l/ || { fetch_say "fetch $c: clip rc=$?"; rc=1; }
    rsync -a -e "$SSH" $BOX:$T/out/$l/frames/$c.audio.npy $D/out/$l/frames/ || { fetch_say "fetch $c: sound rc=$?"; rc=1; }
    want=$($SSH $BOX "sha256sum $T/out/$l/frames/$c.yuv" | cut -c1-64)
    for try in 1 2 3; do
      [ -s $y ] && [ -n "$want" ] && [ "$(sha256sum $y | cut -c1-64)" = "$want" ] && break
      $SSH $BOX "nice -n 19 zstd -9 -T4 -q -c $T/out/$l/frames/$c.yuv" | zstd -d -q -c > $y.part && mv $y.part $y
    done
    if [ -n "$want" ] && [ "$(sha256sum $y 2>/dev/null | cut -c1-64)" = "$want" ]; then fetch_say "ok $c"; else fetch_say "FAILED frames $c"; rc=1; fi
  done
done
exit $rc
