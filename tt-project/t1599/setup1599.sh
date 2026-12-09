#!/bin/bash
# t1599, blx04 side: the lane's CPU-and-disk set-up on f302 after `stage1599.sh lane` and `small`, as one batch:
# build copy and venv side by side, the import check, links to the weights sulphur lets us read in place (its task
# 9933: /mnt/sulphur/models/minimax-h3 and /mnt/sulphur/srv/models/hyperflow-flash/fl2va_bf16), their sha256 against
# blx04's lists, the route file. Opens no device, submits nothing, writes only inside the lane folder.
# Run: ttp detach setup1599 --lock om-f3-gbh02 --step none -- tt-project/t1599/setup1599.sh
# Each step has its own DONE marker on the box, so a second run goes on where the first ended.
set -uo pipefail
S=/home/smarton/fasth3/tt-metal/tt-project/t1599/stage1599.sh
say() { echo "setup1599 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
t0=$(date +%s)
$S build > /dev/null 2>&1 & bp=$!
$S box venv; v=$?
wait $bp; b=$?
say "build copy rc=$b, venv rc=$v, $(($(date +%s) - t0)) s"
[ $b = 0 ] && [ $v = 0 ] || exit 3
$S box check || { say "import check failed"; exit 4; }
$S box link flash /mnt/sulphur/srv/models/hyperflow-flash || exit 5
$S box link base /mnt/sulphur/models/minimax-h3 || exit 5
$S box link transformer /mnt/sulphur/models/minimax-h3 || exit 5
$S box sha SHA256SUMS.flash models/flash flash || exit 6
$S box sha SHA256SUMS.minimax-h3 models/minimax-h3 base @base || exit 6
$S route broker python3 /home/sulphur/ltx-server/deploy/host/ltx-idle-check || exit 7
say "SETUP_PROOF_READY $(($(date +%s) - t0)) s: tree, build, venv, import check, Flash and base weights linked and sha256-equal, ROUTE"
# the base transformer is not loaded by a Flash clip: checked last, for the lane's other clips
$S box sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer @transformer || exit 8
say "SETUP_OK $(($(date +%s) - t0)) s"
