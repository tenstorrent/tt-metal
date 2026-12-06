#!/usr/bin/env bash
# Task 1388: dynamic_degree of h3c's clips of seeds 45-51 (chain c1388h3c's job), once post1388h3c.sh has exported
# them: waits for log/post-h3c.done, then vb1388.sh's lists of at most 3 clips, each through harness/bin/fasth3-score.
# h3c's clips of seeds 42 43 44 and served's of all 10 seeds are in vbten1388.sh's lists; rows that have a score are
# skipped. Starts, stops or signals no scoring process itself.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1388
G=/home/smarton/fasth3/private/blur-olderos/twopass
n=0
while [ ! -e "$G/log/post-h3c.done" ]; do
    n=$((n + 1)); [ $n -le 840 ] || { echo "vbh3c1388: the post step has not ended after 7 hours: stop"; exit 3; }
    sleep 30
done
exec bash "$D/vb1388.sh" h3cdd "h3c" "45 46 47 48 49 50 51" dd
