#!/bin/bash
# task 1937: wait probe, read-only. exit 0 once a new converted leaf (task 1936's) is in the lane's cache/dit on
# yyz2-c21u08 and no file under the leaves changed in the last 5 minutes, or at 16:30 PST 12-15 at the latest; 1 while not.
D=/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3
W="task 1937: waits on the leaf of task 1936 on yyz2-c21u08 (3 leaves there at 14:44 PST) or the coordinator's word"
if [ "$(date +%s)" -ge 1797381000 ]; then echo "task 1937: 16:30 PST reached, the wait is over"; exit 0; fi
out=$(timeout 45 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 "ls -d $D/transformer_resident_* 2>/dev/null | wc -l; find $D/transformer_resident_* -xdev -mmin -5 2>/dev/null | head -n 1 | wc -l" 2>/dev/null) || { echo "$W"; exit 1; }
set -- $out
if [ "${1:-0}" -ge 4 ] && [ "${2:-1}" -eq 0 ]; then echo "task 1937: a fourth leaf is on the disk and quiet, the wait is over"; exit 0; fi
echo "$W"; exit 1
