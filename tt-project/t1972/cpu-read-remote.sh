#!/bin/bash
# Task 1972, on yyz2-c31u02 (CPUs only): the clip measures of task 1965's six clips. Run by cpu-read.sh.
set -euo pipefail
cd /mnt/raid/smarton/fasth3-t1972
export PATH=/mnt/raid/smarton/ttproject-cache/ffmpeg/bin:$PATH
PY=""
for p in /mnt/raid/smarton/fasth3-checks/venv/bin/python /mnt/raid/smarton/ttproject-cache/project-venv/bin/python /mnt/raid/smarton/checks-env/*/bin/python; do
    if "$p" -c "import numpy, PIL, scipy" 2>/dev/null; then PY=$p; break; fi
done
[ -n "$PY" ] || { echo "no python with numpy, PIL and scipy"; exit 3; }
# The driver's start picture of a round-1 timed clip: home.png moved 16 * (10 + seed - 41) px (drive1965.py).
nice -n 19 "$PY" - <<'PYEOF'
from PIL import Image, ImageChops

p = Image.open("home.png").convert("RGB")
print("picture", p.size)
for seed in (42, 43, 44):
    ImageChops.offset(p, 16 * (10 + seed - 41), 0).save(f"pic-s{seed}.png")
PYEOF
for m in still_flicker first_frames picture_offsets; do
    : > out/$m.jsonl
    for s in 42 43 44; do
        nice -n 19 "$PY" h3_clip_measures.py $m --pic pic-s$s.png clips/off-s$s.mp4 clips/on-s$s.mp4 >> out/$m.jsonl
    done
done
rm -rf clips
echo CPU-READ-DONE
