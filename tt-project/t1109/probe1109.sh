#!/bin/bash
# probe1109.sh: task #1109's retry_when (read only, seconds). Exit 0 when a label has ended (its exports and strips
# written, or its chain failed) and has not been read yet, or every label's chain is over; else 1.
# Labels: the sweep (s010 s015 s005 s025, driver sweep1109) and the strength-0 control (s000, driver sweep1109b).
# Then the adapters as the tree runs them: hf (HyperFlow) and lx (LightX2V), driver sweep1109c.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109
open=0
for L in s010 s015 s005 s025 s000 hf lx ${T1109_MORE:-}; do
  [ ! -e $R/out/read-$L.done ] || continue
  if [ -e $R/out/post-$L.done ]; then
    # the two adapters are read in one wake (one model run less): hf waits for lx, at most 45 minutes
    if [ $L = hf ] && [ ! -e $R/out/post-lx.done ] && [ ! -e $R/out/read-lx.done ] && [ "$(cat $D/chain1109-lx.done 2>/dev/null || echo 0)" = 0 ] &&
       [ $(($(date +%s) - $(stat -c %Y $R/out/post-hf.done))) -lt 2700 ]; then open=$((open + 1)); continue; fi
    echo "$L: jobs and exports over, not read yet"; exit 0
  fi
  if [ -s $D/chain1109-$L.done ] && [ "$(cat $D/chain1109-$L.done)" != 0 ]; then echo "$L: chain ended $(cat $D/chain1109-$L.done)"; exit 0; fi
  open=$((open + 1))
done
[ $open -gt 0 ] || { echo "every label read"; exit 0; }
# a driver that is gone with labels open (killed, a reboot) wakes the task too: no marker file would ever come
rc=0; ttp detach --check $D/../state/runs/4059/sweep1109c > /dev/null 2>&1 || rc=$?
[ $rc = 1 ] || { echo "driver sweep1109c is over (detach check $rc) with $open labels open"; exit 0; }
echo "waits on the blx04 broker: $open labels open; $(cat $D/sweep1109.log $D/sweep1109b.log 2>/dev/null | tail -1 | cut -c1-120)"; exit 1
