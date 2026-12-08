#!/bin/bash
# t1548: read-only inventory of a FastH3 staging folder on a Beanfield box. Runs on the box. $1 = folder
d=${1:-/mnt/raid/smarton/fasth3-dev1452}
echo "TOP $d"; ls -la --time-style=+%m-%dT%H:%M "$d" | cut -c1-200
echo "DU depth 1"; timeout 120 du -xh -d1 "$d" 2>/dev/null | sort -h | tail -30
echo "RESULT-LIKE FILES (mp4 png jsonl json npy npz pt safetensors-not log csv txt) outside venv/tree/models, newest first, top 150"
timeout 120 find "$d" -xdev \( -path '*/venv*' -o -path '*/tree-*' -o -path '*/models*' -o -path '*/tt-metal*' -o -path '*/site-packages*' -o -path '*/.git' -o -path '*/sfpi*' -o -path '*/py310*' -o -path '*/python*' \) -prune -o -type f \( -name '*.mp4' -o -name '*.png' -o -name '*.jsonl' -o -name '*.json' -o -name '*.npy' -o -name '*.npz' -o -name '*.pt' -o -name '*.log' -o -name '*.csv' -o -name '*.rc' \) -printf '%TY-%Tm-%TdT%TH:%TM %s %p\n' 2>/dev/null | sort -r | head -150
echo "COUNTS by top dir of such files"
timeout 120 find "$d" -xdev \( -path '*/venv*' -o -path '*/tree-*' -o -path '*/models*' -o -path '*/tt-metal*' -o -path '*/site-packages*' -o -path '*/.git' -o -path '*/sfpi*' \) -prune -o -type f \( -name '*.mp4' -o -name '*.png' -o -name '*.jsonl' -o -name '*.npy' -o -name '*.pt' \) -printf '%h\n' 2>/dev/null | sort | uniq -c | sort -rn | head -60
