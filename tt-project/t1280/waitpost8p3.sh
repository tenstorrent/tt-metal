#!/bin/bash
# waitpost8p3.sh <chain> <label>: task #1280. Waits for the pair's chain (pair-eros / pair-mystic) to end, then runs
# post8p3.sh <label> all (exports, rows by RULE-8P3.txt, crops, pairs, table, page) through fasth3-cpu, so the wake
# finds the rows on disk the minute the job is read.
# Run: ttp detach post-eros --idle-ok "waits on the blx04 broker" -- bash tt-project/t1280/waitpost8p3.sh pair-eros v1te
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1280
N=${1:?chain}; L=${2:?label}
O=/home/smarton/fasth3/data/t1280/out/$L
X=/home/smarton/fasth3/private/stream-split/euler/web-8plus3
while [ ! -e "$T/$N.done" ]; do sleep 20; done
echo "WAITPOST $N: chain rc $(cat "$T/$N.done"), jobs $(sort -u "$T/$N.ran" 2>/dev/null | tr '\n' ' ')"
tail -n 3 "$T/$N.results" 2>/dev/null | cut -c1-300
ls "$O"/*.yuv >/dev/null 2>&1 || { echo "WAITPOST $N: no clip kept, no post"; tail -n 20 "$O/run.log" 2>/dev/null | cut -c1-300; exit 0; }
"$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$T/post8p3.sh" "$L" all
rc=$?
echo "WAITPOST $N: post rc $rc"
"$ROOT/tt-project/harness/bin/ttp" progress report result --key "post-$L" "task 1280 pair clips of $L exported and read: $X/rows/rows-$L.txt (post rc $rc)" 2>&1 | tail -n 2 || true
exit 0
