#!/usr/bin/env bash
# Frozen copy of the model folder at a commit, for long served runs: edits in the working tree cannot reach a server
# started with `cd $SNAP && SNAPSHOT=$SNAP serving/...` (Python imports from $SNAP first; tt-metal resolves relative
# kernel paths against the current directory first, so the kernels come from $SNAP too).
# Usage: snapshot.sh [commit (default HEAD)]  -> prints the snapshot directory
set -eu
TT=/home/ttuser/bringup-gemma4-12b-p300/tt-metal
C=$(git -C $TT rev-parse --short=11 "${1:-HEAD}")
SNAP=/home/ttuser/bringup-gemma4-12b-p300/snap/$C
if [ ! -d $SNAP/models/autoports/google_gemma_4_12b_it ]; then
  mkdir -p $SNAP
  git -C $TT archive $C models/autoports/google_gemma_4_12b_it | tar -x -C $SNAP
fi
echo $SNAP
