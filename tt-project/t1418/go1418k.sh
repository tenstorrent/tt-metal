#!/bin/bash
# go1418k.sh: task #1418's locked-camera arms on blx04's broker (RULE-1418-ADDENDUM-LOCKED; coordinator update of
# 02:45 PST 12-07): chain k, label mys, arm Sk with the chat agent's locked text (case ex4lk) on the first+last job,
# then as optional the start-picture job (arm S) with that text less the plant clause (ex4lkn) and with it whole
# (ex4lks). At most 2 jobs. Then the CPU post step; ends by writing post.k.done (chain exit code and the post step's
# last line). It measures and exports only; no row is quoted from it before the looks.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/post.k.done
bash $D/chain1418.sh k mys "$(cat $D/plan-k.txt)" "$(cat $D/opt-k.txt)" 2; rk=$?
bash $D/post1418.sh > $D/post.k.log 2>&1
n=$(ls /home/smarton/fasth3/data/t1418/out/mys/ 2>/dev/null | grep -cE '^mys-ex4lk[ns]?-.*\.json$')
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') k=$rk records=$n $(tail -1 $D/post.k.log)" > $D/post.k.tmp && mv $D/post.k.tmp $D/post.k.done
ttp obligation progress o569 "t1418 locked-camera job measured (chain k exit $rk, $n locked-text records): tt-project/t1418/post.k.done; rows under /home/smarton/fasth3/private/mystic-chili/rows/arms" > /dev/null 2>&1 || true
