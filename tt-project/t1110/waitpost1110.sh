#!/bin/bash
# t1110: wait (detached, a slow check) for a device chain's end marker, then the exports, strips and bgkept lines of
# every ok cell (post1110.sh) and of the relayer's three served 10 s 1344x768 clips (read only: they stand for that cell).
#   waitpost1110.sh [label]     default ctl
set -u
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference
CPU=$R/tt-project/harness/bin/fasth3-cpu; PY=$R/python_env/bin/python
label=${1:-ctl}
export PYTHONDONTWRITEBYTECODE=1
cd $R
until [ -e $D/chain1110-$label.done ]; do sleep 30; done
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') chain $label ended: $(tail -1 $D/chain1110-$label.results)"
bash $D/post1110.sh
mkdir -p $OUT/strips
for s in 42 43 44; do
  clip=/home/smarton/chat-run/drift2/mystic8d-ex4-i2v-10s_$s.mp4; b=relayer-served-mystic025-dense-10s-1344x768-s$s
  [ -s $clip ] || { echo "$clip: gone"; continue; }
  [ -s $OUT/strips/$b.png ] || $CPU bash $D/strip1110.sh $clip $OUT/strips/$b.png 672
  grep -q "\"$(basename $clip)\"" $OUT/bgkept.jsonl 2>/dev/null || $CPU $PY -I $D/bgkept.py $clip >> $OUT/bgkept.jsonl
  grep "\"$(basename $clip)\"" $OUT/bgkept.jsonl | tail -1
done
ttp progress report result --key "post-$label" "device control $label: exports, strips and bgkept lines written" > /dev/null 2>&1 || true
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') post done"
