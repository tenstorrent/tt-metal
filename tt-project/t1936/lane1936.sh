#!/bin/bash
# Task 1936 (project host, under fasth3-cpu): the table's measures for the clips of an om-f3-gbh02 lane folder. The
# lane brings exported clips only (no frames), so: rows1936.py --ref on each k25 clip (S wall / knit / mouth, F, F23,
# teeth; no raw and no luma lines), first frames against the start picture on the u00 clips, background against the
# full recipe's clip of the same seed once the folder has one, then table1936.py. What has its row is skipped.
#   fasth3-cpu env PATH="$PATH" bash lane1936.sh <lane folder>
D=${1:?lane folder}; Q=/home/smarton/fasth3/data/t1936; R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python
T=$Q/tree/models/tt_dit/tests/models/ltx/tools; PIC=/home/smarton/fasth3/data/t1912/in/home.png; K=$R/tt-project/t1936
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
A=()
for f in "$D"/post-*.ok; do
  [ -e "$f" ] || continue; n=$(basename "$f" .ok); n=${n#post-}; [ -e "$D/$n-k25.mp4" ] && A+=("$n=$D/$n-k25.mp4")
done
[ ${#A[@]} -gt 0 ] || { echo "T1936 LANE no clips in $D"; exit 0; }
grep -- '-srv-s4' "$Q/clips/measures.jsonl" | while IFS= read -r l; do   # the served clips' rows, which the table reads
  c=${l#*\"clip\": \"}; c=${c%%\"*}; grep -q "\"clip\": \"$c\"" "$D/measures.jsonl" 2> /dev/null || echo "$l" >> "$D/measures.jsonl"
done
$PY "$K/rows1936.py" "$D" --ref "${A[@]}" | tail -n 1 || echo "T1936 LANE ROWS FAIL"
N=$(ls "$D"/*-u00.mp4 | wc -l)
if [ "$(cat "$D/first_frames.n" 2> /dev/null)" != "$N" ]; then
  $PY "$T/h3_clip_measures.py" first_frames --pic "$PIC" "$D"/*-u00.mp4 > "$D/first_frames.tmp" && mv "$D/first_frames.tmp" "$D/first_frames.jsonl" && echo "$N" > "$D/first_frames.n" || echo "T1936 LANE FIRST FAIL"
fi
for s in 42 43 44; do
  [ -e "$D/full-s$s-u00.mp4" ] || { echo "T1936 LANE BG no full clip of seed $s"; continue; }
  for p in "$D"/*-s$s-u00.mp4; do
    a=$(basename "$p" .mp4); [ "$a" = "full-s$s-u00" ] && continue
    grep -q "$a.mp4" "$D/bg.jsonl" 2> /dev/null && continue
    $PY "$T/h3_bg_stability.py" --pair "$D/full-s$s-u00.mp4" "$p" >> "$D/bg.jsonl" || echo "T1936 LANE BG FAIL $a"
  done
done
S=; for s in 42 43 44; do grep -q "^base-s$s-k25.mp4 " "$D/shim.txt" 2> /dev/null && S=$S,$s; done   # seeds whose base has its shim line
[ -n "$S" ] || { echo "T1936 LANE TABLE none: no base clip with a shim line yet"; exit 0; }
T1936_SEEDS=${S#,} $PY -I "$K/table1936.py" "$D" > "$D/table.txt" 2>&1; echo "T1936 LANE TABLE rc $? seeds ${S#,} ($D/table.txt), rows $(wc -l < "$D/measures.jsonl" 2> /dev/null)"
