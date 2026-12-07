#!/bin/bash
# Task 1442's gate before each blx04 submit. Coordinator's update of 09:57 PST 12-07 (message id 3774: HyperFlow
# Flash's jobs go first among FastH3's): "keep at most one job of yours in line and submit none while a `flash` job
# waits in line (read the broker's job rows before each submit)". Read-only on the broker.
# Exit 0: a submit may go. Exit 75: not now, with one constant line saying why (the chain notes each new reason once).
shopt -s nocasematch
st=$(tt-device-mcp status 2>/dev/null) || { echo "t1442 gate: the broker's job rows cannot be read: no submit"; exit 75; }
printf '%s\n' "$st" | grep -q '^QUEUED' || { echo "t1442 gate: the broker's job rows cannot be read: no submit"; exit 75; }
ids=$(printf '%s\n' "$st" | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 ~ /^[0-9]+$/ { print $2 }')
mine=0; flash=0
for id in $ids; do
  c=$(tt-device-mcp status -j "$id" 2>/dev/null | sed -n 's/^Command: //p' | head -1)
  # the short row of the list when the detail gives nothing (a job that left the line meanwhile)
  [ -n "$c" ] || c=$(printf '%s\n' "$st" | awk -v id="$id" '$1 ~ /^[0-9]+$/ && $3 == id && /queued/ { print; exit }')
  case "$c" in *flash*) flash=1 ;; esac
  case "$c" in */tt-project/t1442/*) mine=$((mine + 1)) ;; esac
done
[ $flash = 0 ] || { echo "t1442 gate: a flash job waits in line on blx04 (HyperFlow Flash goes first, message id 3774): no submit"; exit 75; }
[ $mine = 0 ] || { echo "t1442 gate: a job of task 1442 already waits in line on blx04 (at most one): no submit"; exit 75; }
exit 0
