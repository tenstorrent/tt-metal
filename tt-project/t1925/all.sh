#!/bin/bash
# t1925: the device plan in order: the five proof cells, the timing jobs once time.sh is marked ready, the 15 s memory cell
D=$(cd "$(dirname "$0")" && pwd)
bash $D/chain.sh cells || exit $?
if [ -e $D/time.ready ]; then bash $D/time.sh || exit $?; touch $D/time.done; fi
bash $D/chain.sh mem15 || exit $?
if [ ! -e $D/time.done ] && [ -e $D/time.ready ]; then bash $D/time.sh || exit $?; touch $D/time.done; fi
echo "all: done at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
