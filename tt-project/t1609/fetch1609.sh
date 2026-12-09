#!/bin/bash
# t1609: fetch the replay's small JSON results from f201 (no tensors), then build the tables.
set -u
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$H/out"
rsync -a --include='*.json' --exclude='*' f201:/home/smarton/fasth3-f201/t1609/out/ "$H/out/" || exit 1
ssh -o BatchMode=yes f201 'tail -n 3 /home/smarton/fasth3-f201/t1609/replay1609.log; cat /home/smarton/fasth3-f201/t1609/replay1609.rc 2>/dev/null' | cut -c1-200
ls "$H/out" | tr '\n' ' '; echo
python3 "$H/table1609.py" ${1:+--curve "$1"}
