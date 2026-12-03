#!/bin/bash
# waitpost1271.sh: task #1271. Waits for chain1271 (the K job's chain) to end, then runs post1271.sh (exports,
# rows by RULE-DIP (4), pairs and crops) through fasth3-cpu, so the wake finds the K rows on disk.
# Run: ttp detach waitpost1271 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1271/waitpost1271.sh
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1271
RC=${1:?rc file of the chain}
while [ ! -e "$RC" ]; do sleep 30; done
echo "WAITPOST: chain rc $(cat "$RC"), done file $(cat "$T/chain1271.done" 2>/dev/null || echo none)"
tail -n 3 "$T/chain1271.results" 2>/dev/null | cut -c1-300
ls /home/smarton/fasth3/data/t1271/out/v1td/*.yuv >/dev/null 2>&1 || { echo "WAITPOST: no clip kept, no post"; exit 0; }
"$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$T/post1271.sh" all
rc=$?
echo "WAITPOST: post rc $rc"
"$ROOT/tt-project/harness/bin/ttp" progress report result --key k-post "task 1271 K clips exported and read: /home/smarton/fasth3/private/stream-split/dip/k/rows/rows-v1td.txt (post rc $rc)" 2>&1 | tail -n 2 || true
exit 0
