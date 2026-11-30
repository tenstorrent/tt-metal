#!/bin/bash
# bg1048l.sh: background-stability rows of the low-resolution cells (task 1048): each low-res export against the
# 1344x768 control of the same model, forwards, case and seed, with t990/bgstab.py. One fasth3-cpu call per control
# (its 896x512 and 1056x608 arms), so the per-task CPU lock is free between calls. The 1024x576 export is 1344x756,
# which bgstab does not pair with a 1344x768 clip: those clips are scored alone (--one, their own mask) and read
# against the control's own figure. Resumable: rows already written are skipped.
cd "$(dirname "$0")/.." || exit 2
D=/home/smarton/fasth3/private/fine-noise/lowres-upscale
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p "$D/bg/tmp"
bad=0
for ctl in $(awk '{print $2}' "$D/bg-pairs.txt" | sort -u); do
    b=$(basename "$ctl" .mp4)
    grep -F " $ctl " "$D/bg-pairs.txt" | grep -v 1024x576 > "$D/bg/tmp/$b.pairs"
    [ -s "$D/bg/tmp/$b.pairs" ] && { harness/bin/fasth3-cpu "$PY" -I t990/bgstab.py --pairs "$D/bg/tmp/$b.pairs" --out "$D/bg/rows.jsonl" > /dev/null || bad=$((bad + 1)); }
    sleep 3
    for arm in $(grep -F " $ctl " "$D/bg-pairs.txt" | grep 1024x576 | awk '{print $3}'); do
        a=$(basename "$arm" .mp4)
        grep -qF "\"label\": \"$a\"" "$D/bg/one.jsonl" 2> /dev/null && continue
        harness/bin/fasth3-cpu "$PY" -I t990/bgstab.py --one "$arm" --cell "$a" --out "$D/bg/one.jsonl" > /dev/null || bad=$((bad + 1))
        sleep 3
    done
    echo "bg1048l: $b done $(TZ=America/Los_Angeles date '+%H:%M %Z') bad=$bad"
done
echo "bg1048l: ended bad=$bad rows=$(wc -l < "$D/bg/rows.jsonl") one=$(wc -l < "$D/bg/one.jsonl")"
[ "$bad" = 0 ]
