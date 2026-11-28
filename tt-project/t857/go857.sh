#!/bin/bash
# t857: wait for build857 to end (its done marker), freeze the landing head's model code in the `land` snapshot,
# then run the chain. One detached process, so no model run is spent on starting the chain after the build.
# Launch: ttp detach chain857 --idle-ok "waits on the build, then the blx04 broker" -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); HEAD=676427bc1ade849660b00194c5feb4d5e6772b78
for _ in $(seq 1 240); do [ -e $D/build857.done ] && break; sleep 15; done
[ "$(cat $D/build857.done 2>/dev/null)" = 0 ] || { echo "[go857] build not done after 1 h or failed: '$(cat $D/build857.done 2>/dev/null)'"; exit 3; }
echo "[go857] $(date '+%F %T %Z') build done, built commit $(cat $D/COMMIT.build)"
# snap857.sh refuses when anything but models/tt_dit Python (or NOTES.md) differs between the build and the head
[ -e /home/smarton/fasth3/data/t857/snap/land ] || bash $D/snap857.sh land $HEAD
[ "$(cat /home/smarton/fasth3/data/t857/snap/land/SNAP_HEAD)" = $HEAD ] || { echo "[go857] snapshot is not $HEAD"; exit 3; }
exec bash $D/chain857.sh land
