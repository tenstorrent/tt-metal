#!/bin/bash
# Task 1936: the owner's agent's shim.py (read only, message id 6323) on every *-k25.mp4 and *-rawwin.mp4 of a
# folder -> <folder>/shim.txt, one line a clip: <file> and sweater, mouth, wall, hair, each at the end pose (frames
# 215-242) and over the whole clip. A clip that has its line is skipped, so a rerun resumes. About 1.5 min a clip.
#   fasth3-cpu bash shim1936.sh <folder>      (ffmpeg on PATH)
set -u
D=$1; SH=/home/smarton/relayer-momo/tools/shim.py; SPY=/home/smarton/sulphur/ltx-server/.venv/bin/python
n=0; touch "$D/shim.txt"
case ${SHIM_ONLY:-} in   # SHIM_ONLY=k25 or rawwin: only that kind (the exported figures first, meas1936.sh)
  k25) set -- "$D"/*-k25.mp4 ;; rawwin) set -- "$D"/*-rawwin.mp4 ;; *) set -- "$D"/*-k25.mp4 "$D"/*-rawwin.mp4 ;;
esac
for f in "$@"; do
  [ -e "$f" ] || continue; b=$(basename "$f")
  grep -q "^$b " "$D/shim.txt" 2>/dev/null && continue
  r=$("$SPY" -I -B "$SH" "$f" 2>/dev/null | awk -v b="$b" 'NF==9 && $2+0==$2 && $9+0==$9 {print b, $2, $3, $4, $5, $6, $7, $8, $9}' | tail -n 1)
  if [ -n "$r" ]; then echo "$r" >> "$D/shim.txt"; n=$((n + 1)); else echo "T1936 SHIM FAIL $b"; fi
done
echo "T1936 SHIM $n new lines, $(wc -l < "$D/shim.txt" 2>/dev/null || echo 0) in $D/shim.txt"
