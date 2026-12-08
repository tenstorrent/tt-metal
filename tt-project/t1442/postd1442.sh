#!/bin/bash
# postd1442.sh: postc1442.sh for arm $ARM3 (Ls3: L3 with the attention matmul at hifi2; order of 16:55 PST 12-07),
# L3 beside it in every panel and table. Made by tmp/mkls3.py.
# postc1442.sh: rows and looks of arm L3 (label L at 3 forwards; coordinator's update of 13:00 PST 12-07 for task
# #1442: "seed 44 first, then 42 and 43: seconds, sign and leaves flicker, pulse, eyes, fur, colour, head dip").
# Per clip: the same raw export as every arm (x264 veryfast crf 17 mbtree=0), the diff video, t1334's rows (flicker,
# fur, luma, head shift in frames 1-8), the colour row (colour1442.py -> colour3.jsonl); per seed, from the same
# noise beside S, the 49-forward clip and L: the pulse (task 1432's tool, one still mask over the group), 2x crops of
# sign, leaves, fur and eyes, the mean of the diff videos; over the seeds the eye series of the head turn (task
# 1448's rule line H) with crops at the move; then table3_1442.py -> ROWS-L3.txt. Lossless frames of a clip are
# deleted once its rows are written (message id 3804). Rerun adds what is new. Every CPU step runs through fasth3-cpu.
set -u
A3=${ARM3:?arm label, e.g. Ls3}; [ "$A3" != L3 ] || { echo 'L3 is postc1442.sh'; exit 2; }; PF=c$A3
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
DD=/home/smarton/fasth3/data/t1442; R=/home/smarton/fasth3/private/eros-adapters
R22=/home/smarton/fasth3/private/fast-vs-full   # task 1422's results: read only
FR=$DD/frames; M5=$T/t1345/measure1345.py; M4=$T/t1334/measure1334.py; LOOK=$T/t1422/look1422.py
PULSE=/home/smarton/fasth3/private/pulse/adapters/pulse1432.py.used
PIC=/home/smarton/chat-run/chili/ex4-first.jpg   # read only
EYES=310,395,140,70
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-
mkdir -p "$R"/{clips,log,crops,pulse,look,headturn} "$DD/tmp"
exec 9>> "$R/log/post.lock"; flock 9
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/postc.log"; }
first=$FR/ex4-first.png; last=$FR/ex4-last.png
have=
for s in 44 42 43; do
    n=$A3-ex4fl-10-f3-eu-s$s; j=$DD/out/$A3/$n.json; y=${j%.json}.yuv; c=$R/clips/$n-raw.mp4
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
    grep -qs "\"arm\": \"$A3\", \"seed\": $s," "$R/colour3.jsonl" || "$CPU" "$PY" -I -B "$D/colour1442.py" "$first" "$R/colour3.jsonl" "$A3:$s:$c" >> "$R/log/colour.log" 2>&1 </dev/null || log "FAILED colour $n"
    have="$have $s"
done
rm -f "$DD"/out/$A3/*-w.yuv   # the warm-up clip is never read
[ -n "$have" ] || { log "no $A3 clip yet"; exit 0; }
# ---- per seed, same noise: pulse, crops, diff mean beside S, the 49-forward clip and L
for s in $have; do
    n=$A3-ex4fl-10-f3-eu-s$s; L3=L3-ex4fl-10-f3-eu-s$s; S=srv-ex4fl-10-f4-eu-s$s; F=v1n-ex4fl-10-f49-eu-s$s; L4=L-ex4fl-10-f4-eu-s$s
    P=$R/pulse/$PF-s$s
    if [ ! -s "$P-rows.jsonl" ]; then
        { echo "$S|ErosMax low-step file as served|4|$R22/clips/$S-raw.mp4"; echo "$F|ErosMax 50-step file alone|49|$R22/clips/$F-raw.mp4"
          echo "$L4|L, 4 forwards|4|$R/clips/$L4-raw.mp4"; echo "$L3|L3, 3 forwards|3|$R/clips/$L3-raw.mp4"; echo "$n|$A3, 3 forwards|3|$R/clips/$n-raw.mp4"; } > "$P-list.txt"
        "$CPU" "$PY" -I -B "$PULSE" group "$P-rows.jsonl.tmp" "$P-list.txt" > "$R/log/pulse-$PF-s$s.log" 2>&1 </dev/null \
            && mv "$P-rows.jsonl.tmp" "$P-rows.jsonl" && { mv "$P-rows.jsonl.tmp.mask.npy" "$P-rows.jsonl.mask.npy" 2>/dev/null; "$PY" -I -B "$PULSE" table "$P-rows.jsonl" > "$P-table.txt" 2>> "$R/log/pulse-$PF-s$s.log"; } || log "FAILED pulse s$s"
    fi
    ta=("S served, 4=$R22/clips/$S-raw.mp4" "50-step file, 49=$R22/clips/$F-raw.mp4" "L3 3 forwards=$R/clips/$L3-raw.mp4" "$A3 3 forwards=$R/clips/$n-raw.mp4")
    for w in sign:1150,300,192,192:8,24,120 leaves:0,270,192,192:8,24,120 fur:100,330,320,240:8,24,120 eyes:310,395,140,70:8,24,120; do
        wn=${w%%:*}; rest=${w#*:}
        [ -s "$R/crops/$PF-s$s-$wn.jpg" ] || env CROP_FRAMES=${rest#*:} BOX=${rest%%:*} ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$first" "$R/crops/$PF-s$s-$wn.jpg" "${ta[@]}" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED crops $wn s$s"
    done
    [ -s "$R/crops/$PF-eyes-move-s$s.jpg" ] || env CROP_FRAMES=48,52,56,60,64 BOX="$EYES" ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$first" "$R/crops/$PF-eyes-move-s$s.jpg" \
        "S=$R22/clips/$S-raw.mp4" "50=$R22/clips/$F-raw.mp4" "L3=$R/clips/$L3-raw.mp4" "$A3=$R/clips/$n-raw.mp4" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED eye crops s$s"
    [ -s "$R/look/$PF-s$s-diffmean.jpg" ] || "$CPU" "$PY" -I "$LOOK" mean "$R/look/$PF-s$s-diffmean.jpg" 25 240 "$R22/clips/$S-diff.mp4" "$R22/clips/$F-diff.mp4" \
        "$R/clips/$L3-diff.mp4" "$R/clips/$n-diff.mp4" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look mean s$s"
done
# ---- head turn (task 1448's rule line H): the eye series of the L3 clips, read beside the series of the other arms
series=(); for s in $have; do series+=("$A3 s$s=$R/clips/$A3-ex4fl-10-f3-eu-s$s-raw.mp4"); done
o=$R/headturn/series-$A3.txt
if [ ! -s "$o" ] || [ "$(grep -c '^  c ' "$o")" -lt ${#series[@]} ]; then
    env FRS=0-242 QUILL="$EYES" "$CPU" "$PY" -I /home/smarton/fasth3/private/sharp-chili/series.py "$PIC" "${series[@]}" \
        > "$o.tmp" 2>> "$R/log/headturn.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED series"
fi
[ ! -s "$o" ] || "$PY" -I "$T/t1448/dip1448.py" "$R/headturn/series.txt" "$R/headturn/series3.txt" "$o" > "$R/headturn/dip-$A3.txt" 2>> "$R/log/headturn.err" || log "FAILED dip"
ARM3=$A3 "$PY" -I -B "$D/table3_1442.py" > "$R/ROWS-$A3.txt.tmp" 2>> "$R/log/postc.log" && mv "$R/ROWS-$A3.txt.tmp" "$R/ROWS-$A3.txt" || log "FAILED table3"
log "$A3 seeds '$have': rows in $R/ROWS-$A3.txt, crops $R/crops/$PF-s<seed>-{sign,leaves,fur,eyes}.jpg and $PF-eyes-move-s<seed>.jpg, diff mean $R/look/$PF-s<seed>-diffmean.jpg"
du -sh "$DD" 2>/dev/null | tee -a "$R/log/postc.log"
