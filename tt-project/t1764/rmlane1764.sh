#!/bin/bash
# Lane side (bash -s on yyz2-c21u08): removes task 1764's lane folder (ledger entry 9952's undo), after the
# checks of message 5106: only our own files, no mount inside, no process using it. Links inside are counted and
# removed as links (rm never follows them).
set -u
P=/mnt/raid/smarton/fasth3-c21u08/t1764
if [ ! -e "$P" ]; then echo "LANE-FOLDER-GONE already; free now $(df -BG --output=avail /mnt/raid | tail -1 | tr -d ' ')"; exit 0; fi
[ -d "$P" ] && [ ! -L "$P" ] || { echo "REFUSE: not a plain folder"; exit 3; }
other=$(find "$P" -xdev ! -user "$(id -u)" -print -quit)
[ -z "$other" ] || { echo "REFUSE: a file of another user: $other"; exit 3; }
if grep -qF " $P" /proc/mounts; then echo "REFUSE: a mount inside"; exit 3; fi
mine=""
for c in /proc/[0-9]*/cmdline; do
  l=$(tr '\0' ' ' < "$c" 2>/dev/null) || continue
  case "$l" in *t1764/*) mine="$l"; break;; esac
done
[ -z "$mine" ] || { echo "REFUSE: a t1764 process runs: $mine"; exit 3; }
used=""
for fd in /proc/[0-9]*/fd/* /proc/[0-9]*/map_files/* /proc/[0-9]*/cwd; do
  t=$(readlink "$fd" 2>/dev/null) || continue
  case "$t" in "$P"|"$P"/*) used="$fd -> $t"; break;; esac
done
[ -z "$used" ] || { echo "REFUSE: in use: $used"; exit 3; }
n=$(find "$P" -xdev -type f | wc -l); k=$(find "$P" -xdev -type l | wc -l); g=$(du -sx -BM "$P" | cut -f1)
rm -rf --one-file-system -- "$P" || { echo "RM-FAILED"; exit 4; }
echo "LANE-FOLDER-REMOVED $n files, $k links, $g; free now $(df -BG --output=avail /mnt/raid | tail -1 | tr -d ' ')"
