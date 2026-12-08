#!/bin/bash
# next1449.sh <chain to wait for> <file that must exist then> <chain1449.sh arguments...>
# Keeps one job of this task in the device broker's line without a model wake: starts the next chain once chain <chain to wait
# for> has ended (its .done file) and the file it needs from that chain exists. Exit 4: the file is missing, no submit.
set -u
D=$(cd "$(dirname "$0")" && pwd)
A=$1; NEED=$2; shift 2
while [ ! -e "$D/$A.done" ]; do sleep 20; done
[ -e "$NEED" ] || { echo "next1449: $NEED is missing after chain $A; nothing submitted"; exit 4; }
exec bash "$D/chain1449.sh" "$@"
