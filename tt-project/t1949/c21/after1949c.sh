#!/bin/bash
# after1949c.sh <rc file of the chain to wait for> <chain1949c.sh arguments...>
# Starts chain1949c.sh once that file exists, so two chains of this task never send at the same time (task 1949,
# order 6525: the 4-forward chain follows the first chain's 8-forward warm-up). After 40 min it starts anyway.
W=${1:?rc file}; shift
for i in $(seq 1 240); do [ -e "$W" ] && break; sleep 10; done
[ -e "$W" ] || echo "after1949c: $W not there after 40 min: starting anyway"
exec bash "$(dirname "$0")/chain1949c.sh" "$@"
