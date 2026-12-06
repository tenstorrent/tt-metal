#!/usr/bin/env bash
# Task 1388: dynamic_degree of the 10-seed job's clips (svr under served's name and h3t on seeds 45-51, h3c on seeds
# 42 43 44), once post1388ten.sh has exported them: waits for log/post-ten.done, then vb1388.sh's lists of at most 3
# clips, each through harness/bin/fasth3-score. Rows that have a score are skipped. Starts, stops or signals no
# scoring process itself.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1388
G=/home/smarton/fasth3/private/blur-olderos/twopass
n=0
while [ ! -e "$G/log/post-ten.done" ]; do
    n=$((n + 1)); [ $n -le 480 ] || { echo "vbten1388: the post step has not ended after 4 hours: stop"; exit 3; }
    sleep 30
done
exec bash "$D/vb1388.sh" tendd "sv h3t h3c" "42 43 44 45 46 47 48 49 50 51" dd
