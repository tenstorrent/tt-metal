#!/bin/bash
# Task 1560: the one mechanical step once blx04's pause is off and the shared build is done.
# Checks that ltx-rt has not moved under the landing head, then starts the device chain detached.
# Exit 0: chain started, running or done. 3: ltx-rt moved (a rebase is owed: wake at standard tier).
# 75: the build or the box is not ready yet. Run it from a worker run (ttp detach needs its run folder).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1560; W=$P/worktrees/t1560
H=${1:-$(git -C $W rev-parse ttp/t1560-land-flash-15-s-from-text-on-its-own-run-land)}
cd $P/.. || exit 2
pid=$(cat $D/chain1560.pid 2>/dev/null || true)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "GO1560 chain already runs (pid $pid)"; exit 0; fi
if [ -e $D/chain1560.done ]; then echo "GO1560 chain already ended: rc $(head -1 $D/chain1560.done)"; exit 0; fi
git -C $W fetch -q origin ltx-rt || { echo "GO1560 fetch of origin/ltx-rt failed"; exit 75; }
tip=$(git -C $W rev-parse origin/ltx-rt); base=$(git -C $W rev-parse "$H^")
[ "$tip" = "$base" ] || { echo "GO1560 LTX_RT_MOVED: origin/ltx-rt is $tip, the landing head $H sits on $base: rebase first"; exit 3; }
B=$($P/harness/bin/fasth3-build --key $H | tail -1 | cut -d' ' -f2)
[ -n "$B" ] && [ -e "$B/.fh-build-ok" ] || { echo "GO1560 BUILD_NOT_DONE: ${B:-no build path}"; exit 75; }
grep -q "^B=$B;" $D/run1560.sh || { echo "GO1560 run1560.sh names another build than $B"; exit 2; }
timeout 50 $P/harness/bin/fasth3-box-health blx04 >/dev/null 2>&1 || { echo "GO1560 BOX_NOT_READY: fasth3-box-health blx04 fails (pause or broker)"; exit 75; }
exec ttp detach chain1560 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1560/chain1560.sh $H
