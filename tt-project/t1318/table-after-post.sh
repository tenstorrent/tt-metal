#!/bin/bash
# Task 1318: once the detached post job (post1318c, pid given) has ended, write the table again so its rows carry the
# perframe.py cross-check lines. No verdict uses those lines. The table script writes to a temp file and renames it.
set -u
PID=$1
X=/home/smarton/fasth3/private/two-pass-shapes/three-seeds
tail --pid="$PID" -f /dev/null
cd /home/smarton/fasth3/tt-metal/tt-project || exit 2
if [ ! -s "$X/perframe.txt" ]; then echo "table-after-post: no perframe.txt, table left as it is"; exit 0; fi
python3 -I t1318/table1318.py
