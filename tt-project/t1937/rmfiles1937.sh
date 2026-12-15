#!/bin/bash
# task 1937: removal of single files on yyz2-c21u08 (class B: run output whose copy on the project host has the
# same size and sha256). Files only: no folder, no symlink, nothing in a keep path, nothing open, nothing not ours.
# usage on the box: bash -s -- /mnt/raid/smarton/fasth3-c21u08/tmp/rmlist1937-<tag> < rmfiles1937.sh
set -u
T=/mnt/raid/smarton/fasth3-c21u08
export TMPDIR=$T/tmp
L=${1:?list file}; me=$(id -un)
[[ "$L" =~ ^/mnt/raid/smarton/fasth3-c21u08/tmp/rmlist1937-[A-Za-z0-9._-]+$ ]] || { echo "RMF REFUSE list name"; exit 2; }
[ -f "$L" ] && [ ! -L "$L" ] || { echo "RMF REFUSE list missing"; exit 2; }
KEEP="/mnt/raid/smarton/fasth3-t1895 /mnt/raid/smarton/fasth3-t1841 /mnt/raid/smarton/fasth3-t1936 /mnt/raid/smarton/fasth3-checks /mnt/raid/smarton/fasth3-score
/mnt/raid/smarton/fasth3-t1792/venv /mnt/raid/smarton/fasth3-t1792/src-flash
$T/t1895 $T/t1847 $T/t1841 $T/t1936 $T/build-a29b7b89691c $T/tree-a29b7b89691c $T/cache/jit $T/cache/dit
$T/venv $T/home $T/hf-home $T/in $T/bin $T/tasks $T/models"
mapfile -t KS < <(printf '%s\n' $KEEP; cat /mnt/raid/smarton/fasth3-*/KEEP.txt 2>/dev/null | grep '^/')
openf=$(mktemp -p "$T/tmp" open1937.XXXXXX) || exit 2
lsof -u "$me" -Fn 2>/dev/null | sed -n 's/^n//p' | sort -u > "$openf"
avail() { df -BM --output=avail /mnt/raid | tail -1 | tr -dc 0-9; }
b0=$(avail); n=0; r=0; bytes=0
echo "RMF START $(date -u +%Y-%m-%dT%H:%M:%SZ) list=$L lines=$(grep -c . "$L") keep-paths=${#KS[@]} open-names=$(grep -c . "$openf") free=${b0}MiB"
while IFS= read -r P; do
  [ -n "$P" ] || continue
  case "$P" in *..*|*//*) echo "RMF REFUSE $P bad-path"; r=$((r+1)); continue;; esac
  [[ "$P" =~ ^/mnt/raid/smarton/fasth3-[A-Za-z0-9._-]+/[A-Za-z0-9._/-]+[A-Za-z0-9._-]$ ]] || { echo "RMF REFUSE $P not-a-fasth3-path"; r=$((r+1)); continue; }
  why=
  for k in "${KS[@]}"; do [ -n "$k" ] || continue; case "$P/" in "$k"/*) why=$k; break;; esac; done
  [ -n "$why" ] && { echo "RMF REFUSE $P keep: $why"; r=$((r+1)); continue; }
  [ -L "$P" ] && { echo "RMF REFUSE $P is-a-symlink"; r=$((r+1)); continue; }
  [ -f "$P" ] || { echo "RMF REFUSE $P not-a-file-or-missing"; r=$((r+1)); continue; }
  [ "$(stat -c %U -- "$P")" = "$me" ] || { echo "RMF REFUSE $P not-ours"; r=$((r+1)); continue; }
  grep -qxF -- "$P" "$openf" && { echo "RMF REFUSE $P open"; r=$((r+1)); continue; }
  sz=$(stat -c %s -- "$P")
  echo "RMF GO $P $sz"
  if nice -n 19 ionice -c3 rm -f -- "$P"; then n=$((n+1)); bytes=$((bytes+sz)); else echo "RMF FAIL $P"; r=$((r+1)); fi
done < "$L"
a=$(avail)
rm -f -- "$openf" "$L"
echo "RMF_END removed=$n refused=$r bytes=$bytes mib=$((bytes/1048576)) free-before=${b0}MiB free-after=${a}MiB freed=$((a-b0))MiB at $(date -u +%H:%M:%SZ)"
