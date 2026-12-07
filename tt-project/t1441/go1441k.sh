#!/bin/bash
# go1441k.sh: task #1441's Euler recheck of task 1418's locked-text cells on blx04's broker
# (control2/RULE-ADDENDUM-EULER-RECHECK.txt): chain c4, label mys (Mystic 8 as served, file v1tm025, the tree's Euler
# step), the nine clips of plan-c4.txt (LK = case ex4lk arm Ek, LKs = case ex4lks arm E, LKN = case ex4lkn arm E,
# seeds 44, 42, 43) in one job, at most 2. Then the CPU post step (postk1441.sh); ends by writing post.c4.done.
# It measures and exports only.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/post.c4.done
bash $D/chain1441.sh c4 mys "$(cat $D/plan-c4.txt)" - 2; rk=$?
n=0; until [ -s $D/postk1441.sh ] || [ $n -ge 90 ]; do n=$((n + 1)); sleep 20; done  # written while the job waits in line
bash $D/postk1441.sh > $D/post.c4.log 2>&1
n=$(ls /home/smarton/fasth3/data/t1441/out/mys/ 2>/dev/null | grep -cE '^mys-ex4lk[sn]?-10-Ek?-s[0-9]+\.json$')
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') c4=$rk records=$n $(tail -1 $D/post.c4.log)" > $D/post.c4.tmp && mv $D/post.c4.tmp $D/post.c4.done
ttp obligation progress o569 "t1441 Euler recheck of task 1418's LK, LKs, LKN measured (chain c4 exit $rk, $n records): tt-project/t1441/post.c4.done; table /home/smarton/fasth3/private/mystic-chili/control2/rows/EULER-RECHECK.txt" > /dev/null 2>&1 || true
