#!/bin/bash
# t913 retry_when probe (read-only): exit 0 once every named chain ended (its chain913-<name>.done holds its exit
# code; a non-zero one is a failure to read); 1 while waiting. Usage: wait913.sh <chain name>...
D=$(cd "$(dirname "$0")" && pwd); left=
for n in "$@"; do
  m=$D/chain913-$n.done
  if [ ! -e $m ]; then left="$left $n"; elif [ "$(cat $m)" != 0 ]; then echo "t913: chain $n ended rc=$(cat $m)"; exit 0; fi
done
[ -z "$left" ] && { echo "t913: chains $* ended"; exit 0; }
echo "t913: waiting on the blx04 broker for chain(s)$left"; exit 1
