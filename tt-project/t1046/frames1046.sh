#!/bin/bash
# t1046: the start frames of the 6 s start-frame cell. VERDICT.txt records no start-frame cell of the base model, so
# (spec, step 1) each seed's start frame is frame 0 of its cache-off 6 s text clip of the cam-6s cell
# (out_cam6_f158/t2v_<cam>_s<seed>_off.mp4, 1344x768), saved as PNG beside a cases.json with the same two prompts.
#   nice -n 19 fasth3-cpu bash frames1046.sh      a rerun changes nothing
set -euo pipefail
R=/home/smarton/fasth3/data/t927; SRC=$R/out_cam6_f158; DST=$R/cases-kf6; CAM=/home/smarton/fasth3/data/t932/cases-cam
mkdir -p $DST
for s in $(seq 0 19); do
  c=cam$((s % 2 + 1)); f=$SRC/t2v_${c}_s${s}_off.mp4; o=$DST/${c}_s$s.png
  [ -s $o ] || { ffmpeg -nostdin -v error -y -threads 4 -i $f -frames:v 1 -update 1 $o.part.png && mv $o.part.png $o; }
done
python3 -I - $CAM/cases.json $DST/cases.json <<'PY'
import json, sys
src = json.load(open(sys.argv[1]))
out = {c: {"t2v": src[c]["t2v"], "first": c + "_s{seed}.png"} for c in ("cam1", "cam2")}
json.dump(out, open(sys.argv[2], "w"), indent=1)
PY
ls $DST | wc -l; sha256sum $DST/*.png > $DST/SHA256; file $DST/cam1_s0.png $DST/cam2_s19.png
