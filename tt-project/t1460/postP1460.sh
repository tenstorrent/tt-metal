#!/bin/bash
# t1460: the CPU-only read of the pan (ex2) background clips: S and R of the srv load, L3 of the L load, per seed.
#   bash postP1460.sh
# 1 raw export of each clip (x264 veryfast crf 17 mbtree=0, measure1345 export --arms raw) -> $R/clips
# 2 pairs file (label, S's clip as the dense side, the arm's clip) and t990 bgstab.py --pairs -> $R/bgstab-pan.jsonl, $R/viz
# 3 side-by-side videos S | arm -> $R/side-<label>.mp4
# 4 panrows1460.py -> $R/ROWS-pan.txt, rows-pan.json
# Exit codes: 3 no pair, 4 export, 5 bgstab, 6 rows. A side video that fails is logged, not fatal. Marker: $R/post.done.
# Idempotent (exports, pairs read and side videos that exist are skipped). Every step through fasth3-cpu. Kills nothing.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1460
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
M5=tt-project/t1345/measure1345.py
OS=/home/smarton/fasth3/data/t1460/out/srv
OL=/home/smarton/fasth3/data/t1460/out/L
R=/home/smarton/fasth3/private/fast-vs-full/headturn/pan
FIRST=/home/smarton/fasth3/data/t1460/frames/ex2-first.png
mkdir -p "$R/clips" "$R/log" "$R/viz"
log() { echo "[postP $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
rm -f "$R/post.done"
: > "$R/pairs.txt"
for s in 44 42 43; do
    sb=$OS/srv-ex2fl-10-f4-eu-s$s
    [ -s "$sb.yuv" ] && [ -s "$sb.json" ] || { log "seed $s: no S clip, no pair"; continue; }
    for a in S:$sb R:$OS/srv-ex2fl-10-f3-eu-s$s L3:$OL/L-ex2fl-10-f3-eu-s$s; do
        arm=${a%%:*}; b=${a#*:}; n=$(basename "$b")
        [ -s "$b.yuv" ] && [ -s "$b.json" ] || { log "seed $s: no $arm clip"; continue; }
        c=$R/clips/$n-raw.mp4
        if [ ! -s "$c" ]; then
            "$CPU" "$PY" -I "$M5" export "$b.yuv" "$FIRST" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
                || { log "FAILED export $n: $(tail -3 "$R/log/export.log")"; exit 4; }
            [ -s "$c" ] || { log "FAILED export $n: no $c"; exit 4; }
        fi
        [ "$arm" = S ] || echo "$arm-s$s $R/clips/srv-ex2fl-10-f4-eu-s$s-raw.mp4 $c" >> "$R/pairs.txt"
    done
done
[ -s "$R/pairs.txt" ] || { log "no pair to read"; exit 3; }
log "exports done: $(wc -l < "$R/pairs.txt") pair(s)"
"$CPU" "$PY" tt-project/t990/bgstab.py --pairs "$R/pairs.txt" --out "$R/bgstab-pan.jsonl" --viz "$R/viz" >> "$R/log/bgstab.log" 2>&1 </dev/null \
    || { log "FAILED bgstab: $(tail -3 "$R/log/bgstab.log")"; exit 5; }
log "background read done"
while read -r lab dense armc; do
    o=$R/side-$lab.mp4
    [ -s "$o" ] && continue
    "$CPU" ffmpeg -v error -y -i "$dense" -i "$armc" -filter_complex "[0:v][1:v]hstack=inputs=2[v]" -map "[v]" -c:v libx264 -preset veryfast \
        -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p "$o" >> "$R/log/side.log" 2>&1 </dev/null || log "side video $lab failed (not fatal)"
done < "$R/pairs.txt"
"$CPU" "$PY" -I "$D/panrows1460.py" "$R" > "$R/log/rows.log" 2>&1 </dev/null || { log "FAILED rows: $(tail -3 "$R/log/rows.log")"; exit 6; }
log "rows done: $R/ROWS-pan.txt"
touch "$R/post.done"
