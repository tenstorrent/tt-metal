#!/bin/bash
# t769: freeze models/tt_dit of one commit of worktrees/t769 in $R/snap/<name>: a tree of symlinks into the worktree
# (top level and models/), except models/tt_dit, a real copy of that commit. run769.sh runs pytest with the snapshot
# as rootdir and first on PYTHONPATH, so a queued job runs that commit's model code however the worktree moves on.
# Everything else (the build, ttnn, conftest) is the worktree's: refused when anything but Python under
# models/tt_dit (or NOTES.md) changed since the build (COMMIT.build).
# Usage: snap769.sh <name> [commit]
set -eo pipefail
N=${1:?name}; C=${2:-HEAD}; P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t769; R=/home/smarton/fasth3/data/t769
B=$(cat $P/t769/COMMIT.build); sha=$(git -C $W rev-parse "$C^{commit}")
bad=$(git -C $W diff --name-only $B $sha | grep -vE '^(models/tt_dit/.*\.py|NOTES\.md)$' || true)
[ -z "$bad" ] || { echo "changed since the build $B outside models/tt_dit Python: $bad"; exit 2; }
S=$R/snap/$N; [ ! -e $S ] || { echo "snapshot $N exists"; exit 2; }
T=$S.tmp; rm -rf $T; mkdir -p $T/models
for e in $W/* $W/.[!.]*; do b=$(basename "$e"); [ -e "$e" ] && [ "$b" != .git ] && [ "$b" != models ] && ln -s "$e" "$T/$b"; done
for e in $W/models/* $W/models/.[!.]*; do b=$(basename "$e"); [ -e "$e" ] && [ "$b" != tt_dit ] && ln -s "$e" "$T/models/$b"; done
git -C $W archive $sha models/tt_dit | tar -x -C $T
echo $B > $T/SNAP_BUILD; echo $sha > $T/SNAP_HEAD
mv $T $S; echo "snapshot $S build $B head $sha"
