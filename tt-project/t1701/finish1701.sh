#!/usr/bin/env bash
# Task 1701, after list vb-1701 has ended (model-free, safe to run again): write the rows file from the VB lines,
# copy it into the look folder's rows folder as VBENCH-TTC.txt (our own new file there; no other file is touched)
# and print what the hand-off needs. It starts no scoring and touches no other host.
#   finish1701.sh [<run folder of the detached list>]
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1701
RUN=${1:-$ROOT/tt-project/state/runs/6575}
LOOK=/home/smarton/fasth3/private/flash-look-1210/rows
OUT=$T/rows/VBENCH-TTC.txt

if [ ! -s "$RUN/vb-1701.rc" ]; then
    echo "finish1701: list vb-1701 has not ended yet ($RUN/vb-1701.rc is missing or empty)"
    exit 1
fi
echo "vb-1701 rc: $(cat "$RUN/vb-1701.rc")"
grep -E '^\[(bean|score|exabox)\]' "$RUN/vb-1701.log" | tail -4
wall=$(grep -oE 'in [0-9]+ s' "$RUN/vb-1701.log" | tail -1 | grep -oE '[0-9]+')
python3 -I "$T/vbrows1701.py" "$OUT" ${wall:+"$wall"}
rows_rc=$?
if [ -d "$LOOK" ]; then
    cp "$OUT" "$LOOK/.VBENCH-TTC.txt.tmp" && mv "$LOOK/.VBENCH-TTC.txt.tmp" "$LOOK/VBENCH-TTC.txt" &&
        echo "copied to $LOOK/VBENCH-TTC.txt ($(sha256sum < "$LOOK/VBENCH-TTC.txt" | cut -c1-16))"
else
    echo "finish1701: the look folder's rows folder is gone ($LOOK): rows file kept at $OUT only"
fi
exit $rows_rc
