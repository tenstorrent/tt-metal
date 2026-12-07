#!/bin/bash
# postb1442.sh: rows and looks of the one-switch arms of label L (Ls, Lf, La, Lv; coordinator's order of 12:52 PST
# 12-07 for task #1442). Per clip: the same raw export as every arm (x264 veryfast crf 17 mbtree=0), the diff video,
# the sign-text and leaves flicker (t1334's rows); then on seed 44, from the same noise, the pulse (task 1432's tool,
# one still mask shared by S, the 49-forward clip, L, Lo and the arms present), the 2x crops of sign and leaves and
# the mean of the diff videos; then tableb1442.py. Lossless frames of a clip are deleted once its rows are written
# (message id 3804). Rerun adds what is new. Every CPU step runs through fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
DD=/home/smarton/fasth3/data/t1442; R=/home/smarton/fasth3/private/eros-adapters
R22=/home/smarton/fasth3/private/fast-vs-full   # task 1422's results: read only
FR=$DD/frames; M5=$T/t1345/measure1345.py; M4=$T/t1334/measure1334.py; LOOK=$T/t1422/look1422.py
PULSE=/home/smarton/fasth3/private/pulse/adapters/pulse1432.py.used
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-
mkdir -p "$R"/{clips,log,crops,pulse,look} "$DD/tmp"
exec 9>> "$R/log/post.lock"; flock 9
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/postb.log"; }
first=$FR/ex4-first.png; last=$FR/ex4-last.png
for l in Ls Lf La Lv; do for s in 44 42; do
    n=$l-ex4fl-10-f4-eu-s$s; j=$DD/out/$l/$n.json; y=${j%.json}.yuv; c=$R/clips/$n-raw.mp4
    [ -s "$j" ] || continue
    grep -q '"error"' "$j" && { log "$n: its record carries an error, left out"; continue; }
    if [ ! -s "$c" ]; then
        [ -s "$y" ] || { log "$n: no lossless frames and no export"; continue; }
        "$CPU" "$PY" -I "$M5" export "$y" "$first" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; continue; }
        log "exported $n"
    fi
    if [ ! -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$DD/tmp/$n-diff.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$DD/tmp/$n-diff.mp4" "$R/clips/$n-diff.mp4" || log "FAILED diff $n"
    fi
    grep -qs "\"$n-raw" "$R/rows.jsonl" || "$CPU" "$PY" -I "$M4" rows "$R" "$first" "$last" "$c" >> "$R/log/rows.log" 2>&1 </dev/null || log "FAILED rows $n"
    if grep -qs "\"$n-raw" "$R/rows.jsonl" && [ -s "$R/clips/$n-diff.mp4" ]; then rm -f "$y"; fi
done; done
rm -f "$DD"/out/L[sfav]/*-w.yuv   # the warm-up clips are never read
# ---- seed 44, same noise: pulse, crops, diff mean over the arms present
S=srv-ex4fl-10-f4-eu-s44; F=v1n-ex4fl-10-f49-eu-s44; sig=; mine=
for l in Ls Lf La Lv; do [ -s "$R/clips/$l-ex4fl-10-f4-eu-s44-raw.mp4" ] && { sig="$sig$l"; mine="$mine $l"; }; done
[ -n "$sig" ] || { log "no one-switch clip of seed 44 yet"; exit 0; }
P=$R/pulse/b-s44-$sig
if [ ! -s "$P-rows.jsonl" ]; then
    { echo "$S|ErosMax low-step file as served|4|$R22/clips/$S-raw.mp4"; echo "$F|ErosMax 50-step file alone|49|$R22/clips/$F-raw.mp4"
      echo "L-ex4fl-10-f4-eu-s44|L, speed defaults on|4|$R/clips/L-ex4fl-10-f4-eu-s44-raw.mp4"
      echo "Lo-ex4fl-10-f4-eu-s44|Lo, the four off|4|$R/clips/Lo-ex4fl-10-f4-eu-s44-raw.mp4"
      for l in $mine; do echo "$l-ex4fl-10-f4-eu-s44|$l, one of the four off|4|$R/clips/$l-ex4fl-10-f4-eu-s44-raw.mp4"; done; } > "$P-list.txt"
    "$CPU" "$PY" -I -B "$PULSE" group "$P-rows.jsonl.tmp" "$P-list.txt" > "$R/log/pulse-b-s44.log" 2>&1 </dev/null \
        && mv "$P-rows.jsonl.tmp" "$P-rows.jsonl" && { mv "$P-rows.jsonl.tmp.mask.npy" "$P-rows.jsonl.mask.npy" 2>/dev/null; "$PY" -I -B "$PULSE" table "$P-rows.jsonl" > "$P-table.txt" 2>> "$R/log/pulse-b-s44.log"; } || log "FAILED pulse $sig"
fi
ta=("S served, 4=$R22/clips/$S-raw.mp4" "50-step file, 49=$R22/clips/$F-raw.mp4" "L defaults on=$R/clips/L-ex4fl-10-f4-eu-s44-raw.mp4" "Lo four off=$R/clips/Lo-ex4fl-10-f4-eu-s44-raw.mp4")
df=("$R22/clips/$S-diff.mp4" "$R22/clips/$F-diff.mp4" "$R/clips/L-ex4fl-10-f4-eu-s44-diff.mp4" "$R/clips/Lo-ex4fl-10-f4-eu-s44-diff.mp4")
for l in $mine; do
    case $l in Ls) t="Ls attention matmul hifi2" ;; Lf) t="Lf feed-forward matmul hifi2" ;; La) t="La all-gather matmul accurate" ;; Lv) t="Lv decode overlap 64" ;; esac
    ta+=("$t=$R/clips/$l-ex4fl-10-f4-eu-s44-raw.mp4"); df+=("$R/clips/$l-ex4fl-10-f4-eu-s44-diff.mp4")
done
for w in sign:1150,300,192,192:24,120,200 leaves:0,270,192,192:24,120,200; do
    wn=${w%%:*}; rest=${w#*:}
    [ -s "$R/crops/b-s44-$sig-$wn.jpg" ] || env CROP_FRAMES=${rest#*:} BOX=${rest%%:*} ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$first" "$R/crops/b-s44-$sig-$wn.jpg" "${ta[@]}" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED crops $wn"
done
[ -s "$R/look/b-s44-$sig-diffmean.jpg" ] || "$CPU" "$PY" -I "$LOOK" mean "$R/look/b-s44-$sig-diffmean.jpg" 25 240 "${df[@]}" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look mean"
"$PY" -I -B "$D/tableb1442.py" "$P-rows.jsonl" > "$R/ROWS-b.txt.tmp" 2>> "$R/log/postb.log" && mv "$R/ROWS-b.txt.tmp" "$R/ROWS-b.txt" || log "FAILED tableb"
log "one-switch arms '$sig': rows in $R/ROWS-b.txt, crops $R/crops/b-s44-$sig-{sign,leaves}.jpg, diff mean $R/look/b-s44-$sig-diffmean.jpg"
du -sh "$DD" 2>/dev/null | tee -a "$R/log/postb.log"
