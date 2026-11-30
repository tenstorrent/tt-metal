#!/bin/bash
# post1025.sh <cell>...: the CPU steps of each cell whose 8 clips are on disk, one process at a time (fasth3-cpu), safe
# to rerun: background rows (t990/bgstab.py -> post/bg/<cell>.jsonl, pictures in the sheet's bg/), the first pass
# (first1025.py frames), the audio's own quality (t1007/audioq1007.py; it knows the arms dense and sol, so the default
# is linked under the name sol in data/t1025/alias/<cell>; its files go to data/t1007/post/audio/t1025-<cell>/), then
# the table (first1025.py table -> post/cells.txt). The look's pictures and clips are can1025.py's, not made here.
# Launch: ttp detach <name> -- bash tt-project/t1025/post1025.sh <cell>...
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1025; H=$G/tt-project/harness/bin
D=/home/smarton/fasth3/data/t1025; O=$D/out-land-9cf21b09f31b; P=$D/post
S=/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/t2va-can; PY="$G/python_env/bin/python -I"
say() { echo "[post1025] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
mkdir -p $P/bg $P/vb
rc=0
for c in "$@"; do
  [ "$(ls $O/$c/*.mp4 2> /dev/null | wc -l)" = 8 ] || { say "$c: not 8 clips yet, left out"; rc=1; continue; }
  if [ ! -s $P/bg/$c.done ]; then
    mkdir -p $S/bg/$c
    if $H/fasth3-cpu $G/python_env/bin/python $G/tt-project/t990/bgstab.py $O/$c $O/$c --dense-glob 'dense_s*.mp4' \
        --arm-glob 'default_s*.mp4' --cell $c --out $P/bg/$c.jsonl --viz $S/bg/$c > $P/bg/$c.log 2>&1; then
      wc -l < $P/bg/$c.jsonl > $P/bg/$c.done; say "$c: background rows $(cat $P/bg/$c.done)"
    else
      rc=1; say "$c: bgstab failed: $(tail -1 $P/bg/$c.log)"
    fi
  fi
  $H/fasth3-cpu $PY $T/first1025.py frames $c > $P/first-$c.log 2>&1 || { rc=1; say "$c: first pass failed: $(tail -1 $P/first-$c.log)"; }
  if [ ! -s /home/smarton/fasth3/data/t1007/post/audio/t1025-$c/audio.json ]; then
    mkdir -p $D/alias/$c
    for f in $O/$c/dense_s*.mp4 $O/$c/dense_s*.audio.npy $O/$c/results.jsonl; do ln -sf $f $D/alias/$c/; done
    for f in $O/$c/default_s*.mp4 $O/$c/default_s*.audio.npy; do b=$(basename $f); ln -sf $f $D/alias/$c/sol_${b#default_}; done
    $H/fasth3-cpu $PY $G/tt-project/t1007/audioq1007.py $D/alias/$c t1025-$c $c > $P/audio-$c.log 2>&1 || say "$c: audio (best effort) rc=$?: $(tail -1 $P/audio-$c.log)"
  fi
  $PY $T/first1025.py table > /dev/null 2> $P/table.err || say "table failed: $(tail -1 $P/table.err)"
  say "$c: done"
done
exit $rc
