#!/bin/bash
# t767: freeze the SDPA device kernels of worktrees/t767 as they are now in $R/snap/<name>: a runtime root made of
# symlinks into the worktree, except ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels, a real copy. A queued
# job then JIT-compiles this state however the worktree moves on. Host code is not frozen: refused when it differs
# from the build (COMMIT.build), and run767.sh refuses a snapshot of another build.
# Usage: snap767.sh <name>
set -eo pipefail
N=${1:?name}; P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t767; R=/home/smarton/fasth3/data/t767
K=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
B=$(cat $P/t767/COMMIT.build)
git -C $W diff --quiet $B -- ttnn/cpp tt_metal ":!$K" || { echo "host code differs from the build $B: rebuild first"; exit 2; }
S=$R/snap/$N; [ ! -e $S ] || { echo "snapshot $N exists"; exit 2; }
T=$S.tmp; rm -rf $T; mkdir -p $T
src=$W; dst=$T
IFS=/ read -ra parts <<< "$K"
for p in "${parts[@]}"; do
  for e in "$src"/* "$src"/.[!.]*; do
    [ -e "$e" ] || continue; b=$(basename "$e")
    [ "$b" = "$p" ] || [ "$b" = .git ] || ln -s "$e" "$dst/$b"
  done
  src=$src/$p; dst=$dst/$p; mkdir "$dst"
done
rmdir "$dst"; cp -r "$src" "$dst"
echo $B > $T/SNAP_BUILD; git -C $W rev-parse HEAD > $T/SNAP_HEAD; git -C $W diff HEAD -- $K > $T/SNAP_DIFF
mv $T $S; echo "snapshot $S build $B head $(cat $S/SNAP_HEAD) diff $(wc -l < $S/SNAP_DIFF) lines"
