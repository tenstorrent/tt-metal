#!/bin/bash
# Task 1332: model-free progress reports for obligation o496. One `ttp progress report result` per clip record the
# blx04 jobs finish (chains c1332q7a, c1332q7ah); ends when the post step has written its end marker. No device, no CPU work.
O=/home/smarton/fasth3/data/t1332/out
R=/home/smarton/fasth3/private/blur-olderos
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
seen=$R/log/progress.seen
mkdir -p "$R/log"; touch "$seen"
while :; do
    for j in "$O"/q7a/*.json "$O"/q7ah/*.json; do
        [ -e "$j" ] || continue
        n=$(basename "$j" .json)
        grep -qx "$n" "$seen" && continue
        "$TTP" progress report result --key "$n" "clip $n rendered on blx04 (record $j)" && echo "$n" >> "$seen"
    done
    [ -e "$R/log/post.done" ] && break
    sleep 120
done
echo "prog1332 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $(wc -l < "$seen") clips reported; post step ended"
