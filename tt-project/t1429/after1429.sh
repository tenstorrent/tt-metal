#!/bin/bash
# t1429: when a chain of this task ends, run the CPU post step (post1429.sh) and report the unit. No device.
# Usage: after1429.sh <chain name> ...   A chain's end is tt-project/t1429/<name>.done (chain1429.sh writes it at
# its exit). Per chain: /home/smarton/fasth3/data/t1429/post/done-<name> (the wait probe reads it) and one
# `ttp progress report result` line. Start it after the chains, detached.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1429; R=/home/smarton/fasth3/data/t1429/post
mkdir -p "$R/log"
left=" $* "
while [ -n "${left// /}" ]; do
    hit=
    for n in $left; do [ -e "$D/$n.done" ] && { hit=$n; break; }; done
    [ -n "$hit" ] || { sleep 60; continue; }
    bash "$D/post1429.sh" > "$R/log/after-$hit.out" 2>&1 </dev/null; rc=$?
    echo "$(date -u +%FT%TZ) chain $hit ended with $(cat "$D/$hit.done"); post step rc $rc" > "$R/done-$hit"
    "$T/harness/bin/ttp" progress report result --key "$hit" "chain $hit ended ($(cat "$D/$hit.done")), post step rc $rc: $R/TABLE.txt" || true
    left=" ${left/ $hit / } "
done
