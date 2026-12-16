#!/bin/bash
# Task 1947: remove one staged folder on yyz2-c21u08 by the rule of message id 5106.
# usage: rm-c21u08.sh [--dry] /mnt/raid/smarton/<folder>   (run on blx04; it ssh-es to the box, no sudo)
set -u
DRY=0; [ "${1:-}" = "--dry" ] && { DRY=1; shift; }
D=${1:?folder}
case "$D" in /mnt/raid/smarton/*/*|/mnt/raid/smarton/fasth3-*) ;; *) echo "REFUSED: $D is not under /mnt/raid/smarton"; exit 2 ;; esac
case "$D" in *..*|*/) echo "REFUSED: path form"; exit 2 ;; esac
timeout 240 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 "D='$D' DRY=$DRY bash -s" <<'REMOTE'
set -u
echo "before: $(df -BG --output=avail /mnt/raid | tail -1) free"
[ -d "$D" ] && [ ! -L "$D" ] || { echo "REFUSED: $D is not a real folder"; exit 3; }
me=$(id -u)
other=$(find "$D" -xdev ! -user "$me" -print -quit)
[ -z "$other" ] || { echo "REFUSED: not only our files, e.g. $other"; exit 3; }
links=$(find "$D" -xdev -type l -print | head -5)
[ -z "$links" ] || { echo "REFUSED: symlinks inside (check each by hand): $links"; exit 3; }
mounts=$(findmnt -rn -o TARGET | grep -F "$D/" | head -3)
[ -z "$mounts" ] || { echo "REFUSED: mount point inside: $mounts"; exit 3; }
users=$(for p in /proc/[0-9]*; do
  for l in "$p/cwd" "$p"/fd/*; do t=$(readlink "$l" 2>/dev/null) || continue
    case "$t" in "$D"|"$D"/*) echo "${p#/proc/} $t"; break ;; esac; done; done | head -5)
[ -z "$users" ] || { echo "REFUSED: in use by: $users"; exit 3; }
echo "ok: $(find "$D" -xdev -type f | wc -l) files, all ours, no links, no mounts, no process of ours inside"
[ "$DRY" = 1 ] && { echo DRY; exit 0; }
rm -rf --one-file-system -- "$D" && echo "removed $D"
echo "after: $(df -BG --output=avail /mnt/raid | tail -1) free"
REMOTE
