#!/bin/bash
# t1598, blx04 side: the lane's CPU-and-disk set-up on f202 after `stage1598.sh lane`, as one batch: the small stage
# (tree, driver, lists, our scripts: slow over the link to Tokyo, so not in a foreground call), build copy and venv side by side, the import check, links to the weights sulphur lets us read in place (its task
# 9933: /home/sulphur/models/minimax-h3 and /home/sulphur/models/hyperflow-flash/fl2va_bf16), their sha256 against
# blx04's lists, the route file. Opens no device, submits nothing, writes only inside the lane folder.
# Run: ttp detach --lock f202 --idle-ok "copies a build to f202 over the link to Tokyo" setup1598 -- tt-project/t1598/setup1598.sh
# Each step has its own DONE marker on the box, so a second run goes on where the first ended.
set -uo pipefail
S=/home/smarton/fasth3/tt-metal/tt-project/t1598/stage1598.sh
say() { echo "setup1598 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
t0=$(date +%s)
$S small || { say "small stage failed"; exit 2; }
say "small stage copied, $(($(date +%s) - t0)) s"
$S build > /dev/null 2>&1 & bp=$!
$S box venv; v=$?
wait $bp; b=$?
say "build copy rc=$b, venv rc=$v, $(($(date +%s) - t0)) s"
[ $b = 0 ] && [ $v = 0 ] || exit 3
$S box check || { say "import check failed"; exit 4; }
$S box link SHA256SUMS.flash /home/sulphur/models/hyperflow-flash models/flash || exit 5
$S box link SHA256SUMS.minimax-h3 /home/sulphur/models/minimax-h3 models/minimax-h3 || exit 5
$S box sha SHA256SUMS.flash models/flash flash || exit 6
$S box sha SHA256SUMS.minimax-h3 models/minimax-h3 base @base || exit 6
$S route broker || exit 7
say "SETUP_PROOF_READY $(($(date +%s) - t0)) s: tree, build, venv, import check, Flash and base weights linked and sha256-equal, ROUTE"
# the base transformer is not loaded by a Flash clip: checked last, for the lane's other clips
$S box sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer /transformer/ || exit 8
say "SETUP_OK $(($(date +%s) - t0)) s"
