#!/bin/bash
# probe1109.sh: task #1109's retry_when (read only, seconds). Exit 0 when a label of the sweep has ended (its exports
# and strips written, or its chain failed) and has not been read yet, or the whole sweep is over; else 1.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109
for L in s010 s015 s005 s025; do
  [ ! -e $R/out/read-$L.done ] || continue
  if [ -e $R/out/post-$L.done ]; then echo "$L: jobs and exports over, not read yet"; exit 0; fi
  if [ -s $D/chain1109-$L.done ] && [ "$(cat $D/chain1109-$L.done)" != 0 ]; then echo "$L: chain ended $(cat $D/chain1109-$L.done)"; exit 0; fi
done
if [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/4035/sweep1109.rc ]; then echo "sweep over"; exit 0; fi
echo "waits on the blx04 broker: $(tail -1 $D/sweep1109.log 2>/dev/null | cut -c1-120)"; exit 1
