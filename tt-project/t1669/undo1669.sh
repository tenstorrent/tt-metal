#!/bin/bash
# Removes only task 1669's own folder from a lane (the ledger entry's undo) and lists, without removing them, the
# factored weight leaves in the lane's shared weight cache (about 32 GB each; a later task may read them).
# Usage: undo1669.sh <lane alias yyz2-c21u08|yyz2-d30u08>
set -eu
B=${1:?lane alias}
case $B in yyz2-c21u08|yyz2-d30u08) T=/mnt/raid/smarton/fasth3-${B#yyz2-} ;; *) echo "lane yyz2-c21u08 or yyz2-d30u08"; exit 2 ;; esac
ssh -o BatchMode=yes "$B" "cd '$T' && nice -n 19 ionice -c3 rm -rf t1669 && echo 'removed $T/t1669' && echo 'factored leaves left in cache/dit:' && nice -n 19 find cache/dit -maxdepth 3 -name '*factored*' | head -n 40"
