#!/bin/bash
# go1441e.sh: task #1441's Euler pair on blx04's broker (control2/RULE-ADDENDUM-EULER.txt): chain c3, label mys
# (Mystic as serving's code samples it since ltx-server 84951674c), arm E on the FreshMart owl start picture, seeds
# 44, 42, 43, case ex1p (text matched to the picture, arm aE) then case ex1 (text as written, arm bE), one job, at
# most 2. Then the CPU post step (post1441.sh); ends by writing post.c3.done. It measures and exports only.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/post.c3.done
bash $D/chain1441.sh c3 mys "$(cat $D/plan-c3.txt)" - 2; rk=$?
bash $D/post1441.sh > $D/post.c3.log 2>&1
n=$(ls /home/smarton/fasth3/data/t1441/out/mys/ 2>/dev/null | grep -cE '^mys-ex1p?-10-E-s[0-9]+\.json$')
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') c3=$rk records=$n $(tail -1 $D/post.c3.log)" > $D/post.c3.tmp && mv $D/post.c3.tmp $D/post.c3.done
ttp obligation progress o569 "t1441 control2 Euler pair measured (chain c3 exit $rk, $n records): tt-project/t1441/post.c3.done; table /home/smarton/fasth3/private/mystic-chili/control2/rows/CONTROL2.txt" > /dev/null 2>&1 || true
