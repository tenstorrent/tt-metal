#!/bin/bash
# FastH3 task 2071: copy the result files that are only on exabox (compare.py's unmatched list) to the project
# host, over the shared connection. Run under `ttp lock exabox` (one rsync of ours at a time).
cd /home/smarton/fasth3/tt-metal || exit 1
CONN=tt-project/harness/bin/fasth3-exabox-conn
K=/home/smarton/fasth3/data/exabox-keep
LIST=${1:-/home/smarton/fasth3/data/t2071/cmp.unmatched.txt}
mkdir -p "$K" || exit 1
exec rsync -a --partial --files-from="$LIST" -e "ssh $($CONN opts)" exabox-login:/data/smarton/fasth3/ "$K"/
