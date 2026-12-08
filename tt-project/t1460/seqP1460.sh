#!/bin/bash
# t1460: the pan (ex2) background jobs, one job of this task in blx04's line at a time: chain panS (srv load: S and R per
# seed), then chain panL (L load: L3 per seed), then the CPU read postP1460.sh. Marker: seq-pan.done. Kills nothing.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1460
bash $D/chain1460.sh panS srv "$(cat $D/plan-panS.txt)" "$(cat $D/opt-panS.txt)" 2; rs=$?
bash $D/chainL1460.sh panL L "$(cat $D/plan-panL.txt)" "$(cat $D/opt-panL.txt)" 2; rl=$?
bash $D/postP1460.sh > $D/post-pan.log 2>&1; rp=$?
echo "panS rc=$rs panL rc=$rl post rc=$rp at $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M PST')" > $D/seq-pan.done
