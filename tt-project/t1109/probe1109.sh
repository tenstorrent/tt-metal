#!/bin/bash
# probe1109.sh: task #1109's retry_when (read only, seconds). Exit 0 when a label has ended (its exports and strips
# written, or its chain failed) and has not been read yet, or every label's chain is over; else 1.
# Labels: the sweep (s010 s015 s005 s025, driver sweep1109) and the strength-0 control (s000, driver sweep1109b).
# Then the adapters as the tree runs them: hf (HyperFlow) and lx (LightX2V), driver sweep1109c.
# Then Turbo's own repaint rate on seeds 45 upward (s000r, the 19:00 PST update), driver sweep1109d (run 4070).
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109
later_open() {  # <label>: exit 0 while a later label of hf, lx, s000r still renders or exports, up to 45 min after this one's exports
  local M seen=0
  [ $(($(date +%s) - $(stat -c %Y $R/out/post-$1.done))) -lt 2700 ] || return 1
  for M in hf lx s000r; do
    [ $M != $1 ] || { seen=1; continue; }
    [ $seen = 1 ] || continue
    [ -e $R/out/post-$M.done ] || [ -e $R/out/read-$M.done ] && continue
    [ "$(cat $D/chain1109-$M.done 2>/dev/null || echo 0)" = 0 ] || continue
    return 0
  done
  return 1
}
open=0
for L in s010 s015 s005 s025 s000 hf lx s000r ${T1109_MORE:-}; do
  [ ! -e $R/out/read-$L.done ] || continue
  if [ -e $R/out/post-$L.done ]; then
    # hf, lx and s000r are read in one wake (two model runs less): a label waits for the later ones, at most 45 minutes
    if later_open $L; then open=$((open + 1)); continue; fi
    echo "$L: jobs and exports over, not read yet"; exit 0
  fi
  if [ -s $D/chain1109-$L.done ] && [ "$(cat $D/chain1109-$L.done)" != 0 ]; then echo "$L: chain ended $(cat $D/chain1109-$L.done)"; exit 0; fi
  open=$((open + 1))
done
[ $open -gt 0 ] || { echo "every label read"; exit 0; }
# a driver that is gone with labels open (killed, a reboot) wakes the task too: no marker file would ever come
# (each driver is checked only while a label of its own is open)
drv() {  # <run>/<driver> <label>...: exit 0 when that driver is over with one of its labels open
  local d=$1 L rc=0; shift
  for L in "$@"; do
    [ -e $R/out/read-$L.done ] || [ -e $R/out/post-$L.done ] || [ -s $D/chain1109-$L.done ] && continue
    ttp detach --check $D/../state/runs/$d > /dev/null 2>&1 || rc=$?
    [ $rc = 1 ] || { echo "driver ${d#*/} is over (detach check $rc) with $L open"; return 0; }
    return 1
  done
  return 1
}
! drv 4059/sweep1109c hf lx || exit 0
! drv 4070/sweep1109d s000r || exit 0
echo "waits on the blx04 broker: $open labels open; $(cat $D/sweep1109.log $D/sweep1109b.log 2>/dev/null | tail -1 | cut -c1-120)"; exit 1
