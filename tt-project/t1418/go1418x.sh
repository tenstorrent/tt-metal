#!/bin/bash
# go1418x.sh: task #1418's control job on blx04's broker (RULE-1418-ADDENDUM-CONTROL.txt; coordinator updates of
# 03:50 and 04:30 PST 12-07): chain x, label mys, arm S as served on the FreshMart owl (ex1, the text agrees with the
# picture) and on the woman-and-yak orbit (ex6), seeds 44, 42, 43, one job, at most 2. Then the CPU post step
# (postx1418.sh); ends by writing post.x.done (chain exit code and the post step's last line). It measures and exports
# only; no row is quoted from it before the looks.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/post.x.done
bash $D/chain1418.sh x mys "$(cat $D/plan-x.txt)" "$(cat $D/opt-x.txt)" 2; rk=$?
bash $D/postx1418.sh > $D/post.x.log 2>&1
n=$(ls /home/smarton/fasth3/data/t1418/out/mys/ 2>/dev/null | grep -cE '^mys-ex[16]-10-S-s[0-9]+\.json$')
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') x=$rk records=$n $(tail -1 $D/post.x.log)" > $D/post.x.tmp && mv $D/post.x.tmp $D/post.x.done
ttp obligation progress o569 "t1418 control job measured (chain x exit $rk, $n control records): tt-project/t1418/post.x.done; table /home/smarton/fasth3/private/mystic-chili/rows/CONTROL.txt" > /dev/null 2>&1 || true
