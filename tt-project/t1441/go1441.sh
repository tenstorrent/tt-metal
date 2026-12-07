#!/bin/bash
# go1441.sh: task #1441's one device job on blx04's broker (control2/RULE.txt): chain c2, label mys (Mystic as
# served), arm S on the FreshMart owl start picture, seeds 44, 42, 43, case ex1p (text matched to the picture, arm a)
# then case ex1 (text as written, arm b), one job, at most 2. Then the CPU post step (post1441.sh); ends by writing
# post.c2.done (chain exit code and the post step's last line). It measures and exports only; no row is quoted from
# it before the looks.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/post.c2.done
bash $D/chain1441.sh c2 mys "$(cat $D/plan-c2.txt)" - 2; rk=$?
bash $D/post1441.sh > $D/post.c2.log 2>&1
n=$(ls /home/smarton/fasth3/data/t1441/out/mys/ 2>/dev/null | grep -cE '^mys-ex1p?-10-S-s[0-9]+\.json$')
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') c2=$rk records=$n $(tail -1 $D/post.c2.log)" > $D/post.c2.tmp && mv $D/post.c2.tmp $D/post.c2.done
ttp obligation progress o569 "t1441 control2 job measured (chain c2 exit $rk, $n records): tt-project/t1441/post.c2.done; table /home/smarton/fasth3/private/mystic-chili/control2/rows/CONTROL2.txt" > /dev/null 2>&1 || true
