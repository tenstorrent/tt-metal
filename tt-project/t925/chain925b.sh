#!/bin/bash
# chain925b.sh: the reuse set (one job) once the timing chain has ended well, so the two never overlap and a
# timing set that failed is read first. Waits on the timing chain's exit file (ttp detach wrote it).
# Launch: ttp detach chain925b --idle-ok "waits on the blx04 broker" -- bash tt-project/t925/chain925b.sh <chain925.rc>
D=$(cd "$(dirname "$0")" && pwd); RC1=${1:?path of the .rc file of the timing chain}
while [ ! -e "$RC1" ]; do sleep 30; done
[ "$(cat "$RC1")" = 0 ] || { echo "[chain925b] the timing chain ended $(cat "$RC1"): reuse set not started"; exit 9; }
SETS=reuse MAX=1 exec bash $D/chain925.sh
