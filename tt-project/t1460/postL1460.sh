#!/bin/bash
# t1460: the CPU-only read of the L chained job (8 clips under load L: arm L3 = f3-eu, arm L = f4-eu, four chained clips
# each), read exactly as post1460.sh reads S, R, F: each of L3 and L judged against S (the srv f4-eu clips) by the same
# rule lines and margins. Idempotent: a rerun skips exports, series and joined videos that exist. Every step runs through
# fasth3-cpu, one process at a time.
#   bash postL1460.sh [<chain name>]
# 1 raw export of each L clip (x264 veryfast crf 17 mbtree=0, measure1345 export --arms raw) -> $RL/clips; S's four are
#   copied from $RS/clips (exported from S's frames if missing there)
# 2 grain1460.py series -> $GB/L-s<k>.npz, L3-s<k>.npz (S's specs passed too: kept when there, rebuilt if missing;
#   picture.json is rewritten from the same fa-first.png and windows, so it stays the same)
# 3 joins1460.py: the rule's rows -> $RL/ROWS-chained-L.txt, rows-chained-L.json
# 4 sheet1460.py: join1..3.png, steps.png (rows S, L3, L); video1460.py: joined-L.mp4, joined-L3.mp4
# 5 meet1460.py rows -> meet-chained-L.json/.txt; meet1460.py stills -> diff-stills-L.png
# 6 records-L.txt: per L clip render_s, video sigmas, weights, leaf cache, per-stage seconds
# Exit codes: 3 inputs missing, 4 export, 5 series, 6 joins, 7 sheets, 8 videos, 9 meet rows, 10 stills, 11 records.
# Marker: $RL/post.done. The lossless frames are NOT deleted here. Kills nothing.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1460
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
M5=tt-project/t1345/measure1345.py
OS=/home/smarton/fasth3/data/t1460/out/srv
OL=/home/smarton/fasth3/data/t1460/out/L
RS=/home/smarton/fasth3/private/fast-vs-full/headturn/chained
RL=${T1460_R:-/home/smarton/fasth3/private/fast-vs-full/headturn/chained-L}   # the two overrides are for a dry run
GB=${T1460_GB:-/home/smarton/fasth3/data/t1460/grain}
FIRST=$OS/fa-first.png
unset T1460_SRC                                   # each arm reads its own out/<prefix>
export T1460_ARMSPEC=S=srv:f4-eu,L3=L:f3-eu,L=L:f4-eu T1460_TEST=L3,L T1460_ROWS_NAME=chained-L
export GRAIN_FUR=740,405,170,160 GRAIN_SIGN=490,600,330,140 GRAIN_LEAVES=1180,420,140,192 GRAIN_EYES=370,270,440,110
mkdir -p "$RL/clips" "$RL/log" "$GB"
log() { echo "[postL $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
rm -f "$RL/post.done"

# 0 inputs
miss=0
for a in L3:L:f3-eu L:L:f4-eu S:srv:f4-eu; do
    p=${a#*:}; p=${p%%:*}
    for k in 1 2 3 4; do
        n=$p-fafl-10-${a##*:}-s44-c$k
        for x in yuv json; do
            [ -s "/home/smarton/fasth3/data/t1460/out/$p/$n.$x" ] || { log "missing /home/smarton/fasth3/data/t1460/out/$p/$n.$x"; miss=1; }
        done
    done
done
[ -s "$FIRST" ] || { log "missing $FIRST"; miss=1; }
[ "$miss" = 0 ] || { log "not all 8 L clips (yuv, json) and S's 4 are there: no rows"; exit 3; }

# 1 raw exports
specs=()
for a in S:srv:f4-eu L3:L:f3-eu L:L:f4-eu; do
    arm=${a%%:*}; p=${a#*:}; p=${p%%:*}
    for k in 1 2 3 4; do
        n=$p-fafl-10-${a##*:}-s44-c$k
        y=/home/smarton/fasth3/data/t1460/out/$p/$n.yuv
        c=$RL/clips/$n-raw.mp4
        [ "$arm" = S ] && [ ! -s "$c" ] && [ -s "$RS/clips/$n-raw.mp4" ] && cp -n "$RS/clips/$n-raw.mp4" "$c"
        if [ ! -s "$c" ]; then
            "$CPU" "$PY" -I "$M5" export "$y" "$FIRST" "$RL/clips" --arms raw >> "$RL/log/export.log" 2>&1 </dev/null \
                || { log "FAILED export $n"; exit 4; }
            [ -s "$c" ] || { log "FAILED export $n: no $c"; exit 4; }
        fi
        specs+=("$arm:$k=$y")
    done
done
log "exports done"

# 2 grain series
"$CPU" "$PY" -I "$D/grain1460.py" series "$GB" "$FIRST" "${specs[@]}" >> "$RL/log/series.log" 2>&1 </dev/null \
    || { log "FAILED series: $(tail -3 "$RL/log/series.log")"; exit 5; }
log "series done"

# 3 rows
"$CPU" "$PY" -I "$D/joins1460.py" "$GB" "$RL/clips" "$RL" > "$RL/log/joins.log" 2>&1 </dev/null \
    || { log "FAILED joins: $(tail -3 "$RL/log/joins.log")"; exit 6; }
log "rows done: $RL/ROWS-chained-L.txt"

# 4 sheets, joined videos
"$CPU" "$PY" -I "$D/sheet1460.py" "$RL" > "$RL/log/sheet.log" 2>&1 </dev/null \
    || { log "FAILED sheets: $(tail -3 "$RL/log/sheet.log")"; exit 7; }
log "sheets done"
"$CPU" "$PY" -I "$D/video1460.py" "$RL" L L3 > "$RL/log/video.log" 2>&1 </dev/null \
    || { log "FAILED videos: $(tail -3 "$RL/log/video.log")"; exit 8; }
log "joined videos done"

# 5 meet rows, difference stills
"$CPU" "$PY" -I "$D/meet1460.py" rows "$RL/meet-chained-L.json" "$OL" L=L:f4-eu L3=L:f3-eu > "$RL/log/meet.log" 2>&1 </dev/null \
    || { log "FAILED meet rows: $(tail -3 "$RL/log/meet.log")"; exit 9; }
"$CPU" "$PY" -I "$D/meet1460.py" stills "$RL/diff-stills-L.png" "$RL" L L3 >> "$RL/log/meet.log" 2>&1 </dev/null \
    || { log "FAILED stills: $(tail -3 "$RL/log/meet.log")"; exit 10; }
log "meet rows and stills done"

# 6 records summary
"$CPU" "$PY" -I -c '
import json, sys
src, out = sys.argv[1], sys.argv[2]
lines = []
for arm, tok in (("L3", "f3-eu"), ("L", "f4-eu")):
    for k in (1, 2, 3, 4):
        n = "L-fafl-10-%s-s44-c%d" % (tok, k)
        g = json.load(open("%s/%s.json" % (src, n))).get
        sec = g("sections_s") or {}
        lines.append("%s  arm %s  render_s %s  video_sigmas %s  weights %s  leaf %s  to_denoise_s %s  step_s %s  "
                     "sections_s %s  decode_total %s" % (
                         n, arm, g("render_s"), g("video_sigmas"), str(g("weights"))[:12], g("leaf"), g("to_denoise_s"),
                         g("step_s"), " ".join("%s %s" % kv for kv in sec.items()), (g("decode_profile") or {}).get("total")))
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
' "$OL" "$RL/records-L.txt" > "$RL/log/records.log" 2>&1 </dev/null \
    || { log "FAILED records: $(tail -3 "$RL/log/records.log")"; exit 11; }
log "records done: $RL/records-L.txt"

echo "post done at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$RL/post.done"
log "done"
