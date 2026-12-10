#!/bin/bash
# Removes only task 1700's own folder from a lane (the ledger entry's undo): <lane folder>/t1700 with its staged
# trees, job files, clips and its kernel caches cache/jit-<build key>. It does not touch the lane's shared folders:
# the builds (build-<key>, also the one stagebuild1700.sh put there: listed, not removed), the weight cache, cache/jit.
# Usage: undo1700.sh <lane alias yyz2-c21u08|yyz2-d30u08>     (run it under the lane's lock: ttp lock <lane> -- ...)
set -eu
B=${1:?lane alias}
case $B in yyz2-c21u08|yyz2-d30u08) T=/mnt/raid/smarton/fasth3-${B#yyz2-} ;; *) echo "lane yyz2-c21u08 or yyz2-d30u08"; exit 2 ;; esac
ssh -o BatchMode=yes "$B" "cd '$T' && nice -n 19 ionice -c3 rm -rf t1700 && echo 'removed $T/t1700' && echo 'builds left on the lane (not removed):' && ls -d build-* DONE-build-* 2> /dev/null | head -n 40"
