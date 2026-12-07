#!/bin/bash
# t1460: the CPU-only read of the chained job (12 clips: arms S, R, F, four chained clips each). Idempotent: a rerun
# skips exports, series and joined videos that exist. Every step runs through fasth3-cpu, one process at a time.
#   bash post1460.sh [<chain name>]
# 1 raw export of each clip (x264 veryfast crf 17 mbtree=0, measure1345 export --arms raw) -> $R/clips
# 2 grain1460.py series (per-frame luma, saturation, cheek grain, motion) -> $GB/<ARM>-s<clip number>.npz, picture.json
# 3 joins1460.py: the rule's rows -> $R/ROWS-chained.txt, rows-chained.json
# 4 sheet1460.py: join1..3.png (3x crops), steps.png (the frame steps at each join)
# 5 video1460.py: joined-<ARM>.mp4 (the four clips, the difference video below)
# Marker: $R/post.done. The lossless frames are NOT deleted here (by hand, once rows and crops agree). Kills nothing.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1460
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
M5=tt-project/t1345/measure1345.py
OUT=${T1460_SRC:-/home/smarton/fasth3/data/t1460/out/srv}     # the three overrides are for a dry run
R=${T1460_R:-/home/smarton/fasth3/private/fast-vs-full/headturn/chained}
GB=${T1460_GB:-/home/smarton/fasth3/data/t1460/grain}
FIRST=$OUT/fa-first.png
export T1460_SRC=$OUT
export GRAIN_FUR=740,405,170,160 GRAIN_SIGN=490,600,330,140 GRAIN_LEAVES=1180,420,140,192 GRAIN_EYES=370,270,440,110
mkdir -p "$R/clips" "$R/log" "$GB"
log() { echo "[post $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
rm -f "$R/post.done"
miss=0
specs=()
for a in S:f4-eu R:f3-eu F:f3r1-2e; do
    for k in 1 2 3 4; do
        n=srv-fafl-10-${a#*:}-s44-c$k
        y=$OUT/$n.yuv
        if [ ! -s "$y" ] || [ ! -s "$OUT/$n.json" ]; then log "missing $n"; miss=1; continue; fi
        c=$R/clips/$n-raw.mp4
        if [ ! -s "$c" ]; then
            "$CPU" "$PY" -I "$M5" export "$y" "$FIRST" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
                || { log "FAILED export $n"; miss=1; }
        fi
        specs+=("${a%%:*}:$k=$y")
    done
done
[ "$miss" = 0 ] || { log "not all 12 clips are there or exported: no rows"; exit 3; }
log "exports done"
"$CPU" "$PY" -I "$D/grain1460.py" series "$GB" "$FIRST" "${specs[@]}" >> "$R/log/series.log" 2>&1 </dev/null \
    || { log "FAILED series"; exit 4; }
log "series done"
"$CPU" "$PY" -I "$D/joins1460.py" "$GB" "$R/clips" "$R" > "$R/log/joins.log" 2>&1 </dev/null \
    || { log "FAILED joins: $(tail -3 "$R/log/joins.log")"; exit 5; }
log "rows done: $R/ROWS-chained.txt"
"$CPU" "$PY" -I "$D/sheet1460.py" "$R" > "$R/log/sheet.log" 2>&1 </dev/null \
    || { log "FAILED sheets: $(tail -3 "$R/log/sheet.log")"; exit 6; }
log "sheets done"
"$CPU" "$PY" -I "$D/video1460.py" "$R" > "$R/log/video.log" 2>&1 </dev/null \
    || { log "FAILED videos: $(tail -3 "$R/log/video.log")"; exit 7; }
log "joined videos done"
echo "post done at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$R/post.done"
log "done"
