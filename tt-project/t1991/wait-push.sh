#!/bin/bash
# exit 0 once the tx5 push ended
R=/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1991-20261216-195249-2589416.json
o=$(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result "$R" 2>&1 | tail -n 1)
echo "tx5 push: $o" | cut -c1-200
case "$o" in *"pushed "*|*"not pushed"*) exit 0;; esac
exit 1
