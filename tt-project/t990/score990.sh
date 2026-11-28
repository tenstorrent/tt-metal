#!/bin/bash
# score990.sh: score every pairs file of cells990.py, one after another (rows already there are skipped).
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t990/score990.sh
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t990
S=/home/smarton/fasth3/private/background-stability
rc=0
while read -r name; do
    [ -s "$D/pairs/$name.pairs" ] || continue
    "$R/python_env/bin/python" "$R/tt-project/t990/bgstab.py" --pairs "$D/pairs/$name.pairs" --out "$D/rows/$name.jsonl" \
        --viz "$S/img" --cell "${name%%.*}" > /dev/null || { echo "failed: $name"; rc=1; }
    echo "done: $name $(wc -l < "$D/rows/$name.jsonl" 2>/dev/null)"
done < "$D/pairs/order.txt"
echo "score990 finished rc=$rc"
exit $rc
