#!/bin/bash
# task 1420: the one command that starts (or restarts) the exabox arm of a seed's CPU reference render.
#   bash tt-project/t1420/start1420.sh [SEED]     (inside a worker run: it uses ttp detach)
# Picks the node (exabox/pick1420.sh: idle, undrained, in the partition, usable by the toolkit's own check) unless a render
# piece of this seed is already on record (then the same node goes on), then launches the chain detached. Exit 1: no node
# now (nothing submitted). Exit 255: exabox not reached. Seeds 42 and 43 need exabox/stage1420.sh SEED first.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; ST=/home/smarton/fasth3/data/t1420/exabox-state; SEED=${1:-44}
mkdir -p "$ST"
if [ -s "$ST/node" ] && grep -q "^s$SEED\.p" "$ST/chain.state" 2> /dev/null; then echo "seed $SEED has pieces on record: node $(head -1 "$ST/node") kept"
else "$E/exabox/pick1420.sh" || exit $?; fi
exec "$R/tt-project/harness/bin/ttp" detach exa1420 --idle-ok "waits on exabox Slurm jobs" -- bash "$E/exa1420.sh" "$SEED"
