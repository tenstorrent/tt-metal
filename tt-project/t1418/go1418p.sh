#!/bin/bash
# go1418p.sh: task #1418's prompt arms on blx04's broker (RULE-1418-ADDENDUM-PROMPTARMS and -4S): chain p, label mys,
# arm S with the texts ex4nc / ex4st / ex4ncst on the start-picture job and Sk with ex4fs on the first+last job, then
# the 4 s clips as optional. At most 2 jobs. Then the CPU post step; ends by writing post.p.done (chain exit code and
# the post step's last line). It measures and exports only; no row is quoted from it before the looks.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/post.p.done
bash $D/chain1418.sh p mys "$(cat $D/plan-p.txt)" "$(cat $D/opt-p.txt)" 2; rp=$?
bash $D/post1418.sh > $D/post.p.log 2>&1
n=$(ls /home/smarton/fasth3/data/t1418/out/mys/ 2>/dev/null | grep -cE '^mys-ex4(nc|st|ncst|fs)-.*\.json$')
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') p=$rp records=$n $(tail -1 $D/post.p.log)" > $D/post.p.tmp && mv $D/post.p.tmp $D/post.p.done
ttp obligation progress o569 "t1418 prompt job measured (chain p exit $rp, $n prompt-arm records): tt-project/t1418/post.p.done; rows under /home/smarton/fasth3/private/mystic-chili/rows/arms" > /dev/null 2>&1 || true
