#!/bin/bash
# t1548: for one Beanfield box: copy FastH3's small result, log and driver files to blx04, check every copied
# file against the box by sha256, and only then remove FastH3's folders there.
# Usage: clean-box.sh <alias> <folder name under /mnt/raid/smarton>...
set -u
A=$1; shift
T=/home/smarton/fasth3/tt-metal/tt-project/t1548
D=/home/smarton/fasth3/data/t1548-kept/$A
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
say(){ echo "$(TZ=America/Toronto date '+%H:%M:%S') EST $A: $*"; }
mkdir -p "$D"
KEEP="out jobs tasks detach bin in tmp runs checks run ref-bf16-s42 ref-lxr-fl-s44 noise-s42"
INC=()
for k in $KEEP; do INC+=("--include=/*/$k/***"); done
say "copy starts"
rc=1
for try in 1 2 3; do
  rsync -az --partial --prune-empty-dirs -e "$SSH" --include='/*/' "${INC[@]}" --exclude='/*/*/' \
    --include='/*/*' --exclude='*' "$A:/mnt/raid/smarton/fasth3-*" "$D/"; rc=$?
  [ $rc = 0 ] && break
  say "copy try $try ended rc=$rc"
done
[ $rc = 0 ] || { say "copy failed, nothing removed"; exit 1; }
( cd "$D" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum ) > "$T/kept-$A.sha256"
n=$(wc -l < "$T/kept-$A.sha256")
say "copied: $n files, $(du -sh "$D" | cut -f1), in $D"
$SSH "$A" 'cd /mnt/raid/smarton && sha256sum -c --quiet -' < "$T/kept-$A.sha256" > "$T/kept-$A.check" 2>&1; rc=$?
[ $rc = 0 ] || { say "sha256 check failed rc=$rc ($(wc -l < "$T/kept-$A.check") lines in kept-$A.check), nothing removed"; exit 1; }
say "sha256 of all $n copied files equals the box's"
say "removal starts: $*"
$SSH "$A" 'bash -s' -- "$@" < "$T/remove-remote.sh"; rc=$?
say "removal ended rc=$rc"
exit $rc
