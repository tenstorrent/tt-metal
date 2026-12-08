#!/bin/bash
# vbwait1526.sh (no arguments): task 1526's VBench scores once a scoring route is up. Model-free, no device, and
# nothing is scored on blx04: it asks the two route probes every 5 minutes (fasth3-score-bean up, fasth3-exabox-conn
# up), and when one passes runs after1526.sh with AFTER1526_VB_ONLY=1 (the list of 18 clips through fasth3-score,
# which picks the route and skips clips already scored, then post/VB.txt). It ends when VB.txt says 18 of 18, or
# after 20 hours (exit 75).
#   ttp detach vbwait1526 --idle-ok "waits on the scoring host" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1526/vbwait1526.sh
set -u
D=$(cd "$(dirname "$0")" && pwd)
H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
V=/home/smarton/fasth3/data/t1526/post/VB.txt
end=$(( $(date +%s) + 72000 ))
while :; do
    if grep -q '18 of 18 listed clips scored' "$V" 2>/dev/null; then echo "vbwait1526: 18 of 18 scored"; exit 0; fi
    [ "$(date +%s)" -lt $end ] || { echo "vbwait1526: no route took all 18 clips in 20 h"; exit 75; }
    if "$H/fasth3-score-bean" up > /dev/null 2>&1 || "$H/fasth3-exabox-conn" up > /dev/null 2>&1; then
        echo "$(TZ=America/Toronto date '+%F %T EST') a route is up: after1526.sh, scores only"
        AFTER1526_VB_ONLY=1 bash "$D/after1526.sh" < /dev/null | tail -n 4
        head -n 1 "$V" 2>/dev/null
        grep -q '18 of 18 listed clips scored' "$V" 2>/dev/null && continue
    fi
    sleep 300
done
