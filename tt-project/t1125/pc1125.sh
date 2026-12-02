#!/bin/bash
# pc1125.sh <rc file of the chain to wait for>
# Part (c) of task #1125, the proof arms from one start noise (hedgehog start frame ex4, seed 44, 10 s, 1344x768):
#   pv  10Eros-Max (v1t) at 8 and 6 forwards: t = the tree's defaults, e = full attention at full resolution;
#       then the card's two passes (k) at 8
#   pm  Mystic 0.25 (m025) at 8: e and k; t (the tree's default, dense for this cell) when the time allows
# One chain after the other and only after the twin chain ended: at most one job of the task is in blx04's line.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" --results 'out/*/*-ex4i-10-*.json' pc -- bash pc1125.sh <rc file>
D=$(cd "$(dirname "$0")" && pwd)
WAIT=${1:?rc file of the chain to wait for}
while [ ! -e "$WAIT" ]; do sleep 30; done
echo "[pc] $(date '+%F %T') $WAIT is there ($(cat "$WAIT")): the proof arms start"
rc=0
bash $D/chain1125.sh pv v1t ex4i-10-f8-t-s44,ex4i-10-f8-e-s44,ex4i-10-f6-t-s44,ex4i-10-f6-e-s44,ex4i-10-f8-k-s44 - 2 || rc=$?
echo "[pc] $(date '+%F %T') pv ended rc $rc"
bash $D/chain1125.sh pm m025 ex4i-10-f8-e-s44,ex4i-10-f8-k-s44 ex4i-10-f8-t-s44 2 || rc=$?
echo "[pc] $(date '+%F %T') pm ended rc $rc"
exit $rc
