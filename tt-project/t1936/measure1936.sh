#!/bin/bash
# Task 1936 measures on my own clips (project host, CPU, one call under fasth3-cpu; a rerun goes on where it stopped):
#   1. export1936.py: every frames-<arm>-s<seed>.npy of out/arms (and base of out/speedoff as speedoff-s<seed>) to
#      <Q>/clips/<name>-u00.mp4 (hqdn3d only) and <name>-k25.mp4 (the export as served today)
#   2. rows1936.py: S wall / knit / mouth raw, u00 and k25, F, F23, teeth, luma -> clips/measures.jsonl
#   3. first frames against the start picture (h3_clip_measures.py, tip tree) on the u00 clips -> first_frames.jsonl
#   4. background stability of each arm against the full recipe's clip of the same seed (h3_bg_stability.py --pair,
#      u00 clips) -> bg.jsonl
#   -> shim1936.sh (the owner's agent's shim.py on the k25 and rawwin files) -> shim.txt -> table1936.py
#   fasth3-cpu bash measure1936.sh [<Q>]
set -u
Q=${1:-/home/smarton/fasth3/data/t1936}; R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python
T=$Q/tree/models/tt_dit/tests/models/ltx/tools; D=$Q/clips; PIC=/home/smarton/fasth3/data/t1912/in/home.png
K=$R/tt-project/t1936; TTP=$R/tt-project/harness/bin/ttp
mkdir -p "$D"
A=()
for f in "$Q"/out/arms/frames-*-s4?.npy; do [ -e "$f" ] || continue; n=$(basename "$f" .npy); A+=("${n#frames-}=$f"); done
for f in "$Q"/out/speedoff/frames-base-s4?.npy; do [ -e "$f" ] || continue; n=$(basename "$f" .npy); A+=("speedoff-${n#frames-base-}=$f"); done
[ ${#A[@]} -gt 0 ] || { echo "T1936 MEASURE no frames"; exit 3; }
echo "T1936 MEASURE ${#A[@]} clips, load $(cut -d' ' -f1 /proc/loadavg)"
$PY "$K/export1936.py" "$D" "${A[@]}" || exit 4
$TTP progress report result --key t1936-export "exports of ${#A[@]} clips" >/dev/null 2>&1
$PY "$K/rows1936.py" "$D" "${A[@]}" || exit 5
$TTP progress report result --key t1936-rows "measure rows of ${#A[@]} clips" >/dev/null 2>&1
N=$(ls "$D"/*-u00.mp4 | wc -l)
if [ "$(cat "$D/first_frames.n" 2>/dev/null)" != "$N" ]; then
  $PY "$T/h3_clip_measures.py" first_frames --pic "$PIC" "$D"/*-u00.mp4 > "$D/first_frames.tmp" && mv "$D/first_frames.tmp" "$D/first_frames.jsonl" && echo "$N" > "$D/first_frames.n" || echo "T1936 FIRST FAIL"
  $TTP progress report result --key t1936-first-frames "first-frames rows of $N clips" >/dev/null 2>&1
fi
for s in 42 43 44; do
  [ -e "$D/full-s$s-u00.mp4" ] || { echo "T1936 BG no full clip of seed $s"; continue; }
  for p in "$D"/*-s$s-u00.mp4; do
    a=$(basename "$p" .mp4); [ "$a" = "full-s$s-u00" ] && continue
    grep -q "$a.mp4" "$D/bg.jsonl" 2>/dev/null && continue
    OMP_NUM_THREADS=4 $PY "$T/h3_bg_stability.py" --pair "$D/full-s$s-u00.mp4" "$p" >> "$D/bg.jsonl" || echo "T1936 BG FAIL $a"
  done
  $TTP progress report result --key "t1936-bg-$s" "background stability rows, seed $s" >/dev/null 2>&1
done
# the masked lossless windows (as the lane's post1936.py makes them) and shim.py on them and on the k25 exports:
# the rule's sweater, mouth and wall figures (RULE.txt, line of 12:35 PST 12-15)
for a in "${A[@]}"; do
  n=${a%%=*}; [ -e "$D/$n-rawwin.mp4" ] && continue
  PYTHONPATH="$K/box:$K:$R/tt-project/t1923/box:$R/tt-project/t1927/box" $PY -c 'import sys, post1936; post1936.rawwin(*sys.argv[1:4])' "$n" "${a#*=}" "$D" || echo "T1936 RAWWIN FAIL $n"
done
bash "$K/shim1936.sh" "$D"
$TTP progress report result --key t1936-shim "shim.py lines of $(wc -l < "$D/shim.txt" 2>/dev/null) files" >/dev/null 2>&1
echo "T1936 MEASURE done rows $(wc -l < "$D/measures.jsonl") bg $(wc -l < "$D/bg.jsonl" 2>/dev/null)"
$PY -I "$R/tt-project/t1936/table1936.py" "$D" > "$D/table.txt" 2>&1; echo "T1936 TABLE rc $? ($D/table.txt)"
