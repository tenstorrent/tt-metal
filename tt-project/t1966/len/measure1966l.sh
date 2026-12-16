#!/bin/bash
# Task 1966, on yyz2-c31u02 (CPU only, nice 19): bash /mnt/raid/smarton/fasth3-t1735/t1966l/measure1966.sh
# whose1959.py (speaker cosines on the spoken line, unchanged) then extra1946.py (peak, clip share, loudness).
set -u
B=/mnt/raid/smarton/fasth3-t1735
T=$B/t1966l
cd "$B" || exit 3
rm -f "$T/measure.done"
nice -n 19 venv/bin/python -I "$T/whose1959.py" "$B" "$T/list1966l.tsv" "$T/out" > "$T/whose.log" 2>&1
rc=$?
nice -n 19 venv/bin/python -I "$T/extra1946.py" "$T" "$T/out/extra.jsonl" >> "$T/whose.log" 2>&1
rc2=$?
echo "done rc=$rc extra=$rc2" > "$T/measure.done"
grep -c '^ROW ' "$T/whose.log"
tail -n 2 "$T/whose.log" | cut -c1-200
[ "$rc" = 0 ] && [ "$rc2" = 0 ]
