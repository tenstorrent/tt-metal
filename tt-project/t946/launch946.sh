#!/bin/bash
# launch946.sh: wait for build946.sh's end marker, then prep946.sh and chain946.sh (model-free; no device step of
# its own: chain946.sh submits through blx04-submit.sh, which checks box health, occupancy and the job lint first).
# Launch: ttp detach chain946 --idle-ok "waits on the build, the blx04 broker, then on scoring places" -- bash tt-project/t946/launch946.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
for i in $(seq 1 180); do [ -e $D/build946.done ] && break; sleep 20; done
[ "$(cat $D/build946.done 2>/dev/null)" = 0 ] || { echo "[launch946] build not good: $(cat $D/build946.done 2>/dev/null)"; echo 3 > $D/chain946.done; exit 3; }
bash $D/prep946.sh || { rc=$?; echo "[launch946] prep946 rc=$rc"; echo 3 > $D/chain946.done; exit $rc; }
exec bash $D/chain946.sh
