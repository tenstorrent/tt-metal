#!/bin/bash
# t1725: has the chain on yyz2-d30u08 ended? exit 0 once it has (whatever the outcome), 1 while it runs. Read-only.
#   probebox1725.sh [<the detached chain's .rc file>]
L=${T1725_L:-/home/smarton/fasth3/data/t1725/box}
if [ -e $L/DONE ] || [ -e $L/FAIL ] || { [ -n "${1:-}" ] && [ -e "$1" ]; }; then
  echo "t1725 chain on yyz2-d30u08 ended: $(ls $L | grep -E '^(DONE|FAIL|pair.ok|case.ok|case.fail|srv.ok)$' | tr '\n' ' ')"; exit 0
fi
echo "t1725 waits on its chain on yyz2-d30u08 (pair, device case, served-order pair)"; exit 1
