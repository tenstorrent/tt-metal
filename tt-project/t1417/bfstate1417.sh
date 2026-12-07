#!/bin/bash
# task 1417, on blx04: copy a render's kept state (noise, text, forwards; no logs) to a Beanfield box through the ssh tunnel, twice
# (the blx04 render may keep a forward meanwhile), then mark it there: state.done holds the number of forwards copied.
# usage: bfstate1417.sh <ssh alias> <state folder>
set -uo pipefail
BOX=$1; S=$2; B=/home/smarton/fasth3-ref1417; K=$(basename "$S")
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
for i in 1 2; do
  rsync -a --partial-dir=.rsync-partial --exclude=run.log --exclude=pieces.log --exclude=projection.txt --exclude=chain-start -e "$SSH" "$S/" "$BOX:$B/ref/$K/"; rc=$?
  echo "$(date -u +%FT%TZ) pass $i rsync rc $rc"
  [ $rc = 0 ] || [ $rc = 24 ] || exit $rc
done
$SSH "$BOX" "ls $B/ref/$K | grep -c -- -fwd- > $B/state.tmp; mv $B/state.tmp $B/state.done; cat $B/state.done"
