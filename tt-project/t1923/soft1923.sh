#!/bin/bash
# Task 1923: detail against the start picture (h3_clip_measures.py first_frames, field soft) for the sharpened clips of
# arm a and d and the second-generation sharpen variants, and the S form in the knit and mouth boxes for those variants.
# Project host, CPU, under fasth3-cpu.   soft1923.sh <clips> <sharp> <tools> <start picture>
set -u
D=$1; S=$2; T=$3; PIC=$4; PY=python_env/bin/python
if [ ! -s "$D/first_frames_sharp.jsonl" ]; then
  $PY "$T/h3_clip_measures.py" first_frames --pic "$PIC" "$D"/a-s4?-u25.mp4 "$D"/a-s4?-u10.mp4 "$D"/d-s4?-u25.mp4 "$S"/a-s4?-g2-*.mp4 > "$D/first_frames_sharp.tmp" && mv "$D/first_frames_sharp.tmp" "$D/first_frames_sharp.jsonl"
fi
echo "T1923 SOFT first_frames $(wc -l < "$D/first_frames_sharp.jsonl")"
$PY - "$S" <<'PYEOF'
import glob, json, os, sys
sys.path.insert(0, "tt-project/t1923")
import measure1923 as m
KNIT, MOUTH = (416, 548, 160, 112), (608, 280, 160, 80)
out = os.path.join(sys.argv[1], "regions_g2.jsonl")
rows = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], "a-s4?-g2-*.mp4"))):
    mp, _, n = m.shimmer_map(p)
    rows.append({"clip": os.path.basename(p)[:-4], "frames": n, "S_knit": round(float(m.patch_mean(mp, KNIT)), 4),
                 "S_mouth": round(float(m.patch_mean(mp, MOUTH)), 4), "S_wall": round(float(m.patch_mean(mp)), 4)})
open(out, "w").write("".join(json.dumps(r) + "\n" for r in rows))
print("T1923 SOFT regions_g2", len(rows))
PYEOF
ttp progress report result --key t1923-soft "first_frames_sharp.jsonl and regions_g2.jsonl written" >/dev/null 2>&1
echo "T1923 SOFT done"
