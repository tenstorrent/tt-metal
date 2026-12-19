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
  # op files this branch changed (705a5d04518 = the run setup's commit): their kernels are JIT-compiled from paths
  # resolved against the current directory first, so the snapshot keeps them too (the host side is the built .so)
  OPS=$(git -C $TT diff --name-only 705a5d04518 $C -- ttnn/cpp)
  [ -n "$OPS" ] && git -C $TT archive $C $OPS | tar -x -C $SNAP
fi
echo $SNAP
