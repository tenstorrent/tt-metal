#!/bin/bash
# probe1109.sh: task #1109's retry_when (read only, seconds). Exit 0 when a label has ended (its exports and strips
# written, or its chain failed) and has not been read yet, or every label's chain is over; else 1.
# Labels: the sweep (s010 s015 s005 s025, driver sweep1109) and the strength-0 control (s000, driver sweep1109b).
# Then the adapters as the tree runs them: hf (HyperFlow) and lx (LightX2V), driver sweep1109c.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109
open=0
for L in s010 s015 s005 s025 s000 hf lx ${T1109_MORE:-}; do
  [ ! -e $R/out/read-$L.done ] || continue
  if [ -e $R/out/post-$L.done ]; then echo "$L: jobs and exports over, not read yet"; exit 0; fi
  if [ -s $D/chain1109-$L.done ] && [ "$(cat $D/chain1109-$L.done)" != 0 ]; then echo "$L: chain ended $(cat $D/chain1109-$L.done)"; exit 0; fi
  open=$((open + 1))
done
[ $open -gt 0 ] || { echo "every label read"; exit 0; }
echo "waits on the blx04 broker: $open labels open; $(cat $D/sweep1109.log $D/sweep1109b.log 2>/dev/null | tail -1 | cut -c1-120)"; exit 1
