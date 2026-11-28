#!/bin/bash
# t913 retry_when probe (read-only): exit 0 once every named chain ended, or one ended without reaching its marker
# (a failure to read); 1 while waiting. Usage: wait913.sh <chain name>...
S=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3310; left=
for n in "$@"; do
  rc=$S/chain913-$n.rc
  if [ ! -e $rc ]; then left="$left $n"; elif [ "$(cat $rc)" != 0 ]; then echo "t913: chain $n ended rc=$(cat $rc)"; exit 0; fi
done
[ -z "$left" ] && { echo "t913: chains $* ended"; exit 0; }
echo "t913: waiting on the blx04 broker for chain(s)$left"; exit 1
