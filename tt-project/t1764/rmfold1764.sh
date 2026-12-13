#!/bin/bash
# Lane side (bash -s on yyz2-c21u08): removes the v1.2 fold task 1764 built (ledger entry 9953), after the
# checks of message 5106: only our own files, no link or mount inside, no process using it.
set -u
P=/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0
if [ ! -e "$P" ]; then echo "FOLD-GONE already; free now $(df -BG --output=avail /mnt/raid | tail -1 | tr -d ' ')"; exit 0; fi
[ -d "$P" ] && [ ! -L "$P" ] || { echo "REFUSE: not a plain folder"; exit 3; }
other=$(find "$P" -xdev ! -user "$(id -u)" -print -quit)
[ -z "$other" ] || { echo "REFUSE: a file of another user: $other"; exit 3; }
link=$(find "$P" -xdev -type l -print -quit)
[ -z "$link" ] || { echo "REFUSE: a link inside: $link"; exit 3; }
if grep -qF " $P" /proc/mounts; then echo "REFUSE: a mount inside"; exit 3; fi
mine=""
for c in /proc/[0-9]*/cmdline; do
  l=$(tr '\0' ' ' < "$c" 2>/dev/null) || continue
  case "$l" in *t1764/*) mine="$l"; break;; esac
done
[ -z "$mine" ] || { echo "REFUSE: a t1764 process runs: $mine"; exit 3; }
used=""
for fd in /proc/[0-9]*/fd/* /proc/[0-9]*/map_files/*; do
  t=$(readlink "$fd" 2>/dev/null) || continue
  case "$t" in "$P"/*) used="$fd -> $t"; break;; esac
done
[ -z "$used" ] || { echo "REFUSE: in use: $used"; exit 3; }
n=$(find "$P" -xdev -type f | wc -l); g=$(du -sx -BG "$P" | cut -f1)
rm -rf -- "$P" || { echo "RM-FAILED"; exit 4; }
echo "FOLD-REMOVED $n files, $g; free now $(df -BG --output=avail /mnt/raid | tail -1 | tr -d ' ')"
