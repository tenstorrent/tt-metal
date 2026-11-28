#!/bin/bash
# t857 copy of t769/snap769.sh: freeze models/tt_dit of one commit of worktrees/t857 in $R/snap/<name>: a tree of
# symlinks into the worktree (top level and models/), except models/tt_dit, a real copy of that commit. run857.sh
# runs pytest with the snapshot as rootdir and first on PYTHONPATH, so the queued job runs the landing head's model
# code however the worktree moves on (a notes commit, the -land branch). Everything else (the build, ttnn, conftest)
# is the worktree's: refused when anything but Python under models/tt_dit (or NOTES.md) changed since the build
# (COMMIT.build).
# Usage: snap857.sh <name> [commit]
set -eo pipefail
N=${1:?name}; C=${2:-HEAD}; P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t857; R=/home/smarton/fasth3/data/t857
B=$(cat $P/t857/COMMIT.build); sha=$(git -C $W rev-parse "$C^{commit}")
bad=$(git -C $W diff --name-only $B $sha | grep -vE '^(models/tt_dit/.*\.py|NOTES\.md)$' || true)
[ -z "$bad" ] || { echo "changed since the build $B outside models/tt_dit Python: $bad"; exit 2; }
S=$R/snap/$N; [ ! -e $S ] || { echo "snapshot $N exists"; exit 2; }
mkdir -p $R/snap
T=$S.tmp; rm -rf $T; mkdir -p $T/models
for e in $W/* $W/.[!.]*; do b=$(basename "$e"); [ -e "$e" ] && [ "$b" != .git ] && [ "$b" != models ] && ln -s "$e" "$T/$b"; done
for e in $W/models/* $W/models/.[!.]*; do b=$(basename "$e"); [ -e "$e" ] && [ "$b" != tt_dit ] && ln -s "$e" "$T/models/$b"; done
git -C $W archive $sha models/tt_dit | tar -x -C $T
echo $B > $T/SNAP_BUILD; echo $sha > $T/SNAP_HEAD
mv $T $S; echo "snapshot $S build $B head $sha"
