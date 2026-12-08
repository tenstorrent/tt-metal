#!/bin/bash
# t1472 step 4: the CPU-only read of the one stream job (clips S and R0; R1a-c are bit-equal to R0). Idempotent: a rerun
# skips exports that exist. Every step runs through fasth3-cpu, one process at a time. Kills nothing.
#   bash post1472.sh
# 1 exports of S and R0 -> $R/clips: -raw (task 1460's export), -ll (lossless x264, so the mp4 readers see the device's own
#   frames), and serving's stream export of release 4b06e1466c68 by export1472.py: -e50 (ToneHold + hqdn3d + unsharp 0.5:
#   the code's value for a one-pass ErosMax stream clip), -e25 (unsharp 0.25: sulphur's note), -e50nt (no ToneHold), -x264
# 2 look1472.py panels (3x crops of eyes, mouth, cheek at frames 0, 8, 24, 120 next to the picture) and the difference
#   videos (frame minus the one before, x8), S left and R right, with a sheet of frames 1, 8, 24, 48, 120, 200
# 3 perframe.py (MARGIN=16) whole frame and in the cheek, mouth and wall windows; luma1472.py; series.py band c in the eyes
#   and mouth windows; grain1448.py series and tables on the lossless frames and on the decoded e50, e25 and raw exports
# Marker: $R/post.done. The lossless frames are not deleted here.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1472
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
OUT=/home/smarton/fasth3/data/t1472/out/srv
R=/home/smarton/fasth3/private/fast-vs-full/headturn/stream-export
T=/home/smarton/fasth3/data/t1472/tmp/post
GB=/home/smarton/fasth3/data/t1472/grain
FIRST=$OUT/fa-first.png
LAST=$OUT/fa-last.png
S=srv-fafl-10-f4-eu-s44-c1
R0=srv-fafl-10-f3-eu-s44-c1
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
ARMS="ll raw x264 e50nt e25 e50"
mkdir -p "$R/clips" "$R/log" "$R/look" "$T" "$GB"
log() { echo "[post $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
rm -f "$R/post.done"
for n in $S $R0; do
    y=$OUT/$n.yuv
    [ -s "$y" ] || { log "missing $y"; exit 3; }
    [ -s "$R/clips/$n-raw.mp4" ] || "$CPU" "$PY" -I tt-project/t1345/measure1345.py export "$y" "$FIRST" "$R/clips" --arms raw \
        >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED raw export $n"; exit 4; }
    [ -s "$R/clips/$n-ll.mp4" ] || "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" \
        -c:v libx264 -preset ultrafast -qp 0 -pix_fmt yuv420p \
        -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0 -r 24 -an "$R/clips/$n-ll.mp4" \
        >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED lossless $n"; exit 4; }
    [ -s "$R/clips/$n-e50.mp4" ] && [ -s "$R/clips/$n-export.json" ] || "$CPU" "$PY" -I "$D/export1472.py" "$y" "$FIRST" "$R/clips" "$n" \
        >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED serving export $n"; exit 4; }
done
log "exports done"
for a in e50 e25 raw; do
    "$CPU" "$PY" -I "$D/look1472.py" "$FIRST" "$R/look" "$a" "S=$R/clips/$S-$a.mp4" "R=$R/clips/$R0-$a.mp4" >> "$R/log/look.log" 2>&1 </dev/null \
        || { log "FAILED look $a"; exit 5; }
    [ -s "$R/diff-$a.mp4" ] || "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$R/clips/$S-$a.mp4" -i "$R/clips/$R0-$a.mp4" -filter_complex \
        "[0:v]$DIFF[a];[1:v]$DIFF[b];[a][b]hstack" $X264 -an "$R/diff-$a.mp4" >> "$R/log/look.log" 2>&1 </dev/null \
        || { log "FAILED diff video $a"; exit 5; }
    "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$R/diff-$a.mp4" -vf \
        "select='eq(n\,1)+eq(n\,8)+eq(n\,24)+eq(n\,48)+eq(n\,120)+eq(n\,200)',scale=1344:-2,tile=1x6" -vsync 0 -frames:v 1 \
        "$R/look/diff-$a.png" >> "$R/log/look.log" 2>&1 </dev/null || { log "FAILED diff sheet $a"; exit 5; }
done
log "looks done"
clips=() lum=("S-yuv=$OUT/$S.yuv" "R-yuv=$OUT/$R0.yuv")
for a in $ARMS; do
    clips+=("$R/clips/$S-$a.mp4" "$R/clips/$R0-$a.mp4")
    lum+=("S-$a=$R/clips/$S-$a.mp4" "R-$a=$R/clips/$R0-$a.mp4")
done
for w in whole: cheek:740,405,170,160 mouth:490,600,330,140 wall:1180,420,140,192; do
    env BOX="${w#*:}" MARGIN=16 "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py "$FIRST" "${clips[@]}" > "$R/log/perframe-${w%%:*}.txt" 2>&1 </dev/null \
        || { log "FAILED perframe ${w%%:*}"; exit 6; }
done
log "perframe done"
"$CPU" "$PY" -I "$D/luma1472.py" "$FIRST" "$LAST" "${lum[@]}" > "$R/log/luma.txt" 2>&1 </dev/null || { log "FAILED luma"; exit 6; }
log "luma done"
ser=()
for a in raw e25 e50; do ser+=("S-$a s44=$R/clips/$S-$a.mp4" "R-$a s44=$R/clips/$R0-$a.mp4"); done
for w in eyes:370,270,440,110 mouth:490,600,330,140; do
    env FRS=0-120 QUILL="${w#*:}" "$CPU" "$PY" -I /home/smarton/fasth3/private/sharp-chili/series.py "$FIRST" "${ser[@]}" \
        > "$R/log/series-${w%%:*}.txt" 2>&1 </dev/null || { log "FAILED series ${w%%:*}"; exit 7; }
done
log "series done"
export GRAIN_FUR=740,405,170,160 GRAIN_SIGN=490,600,330,140 GRAIN_LEAVES=1180,420,140,192 GRAIN_EYES=370,270,440,110
gs=("Sll:1=$OUT/$S.yuv" "Rll:1=$OUT/$R0.yuv")
for a in raw e25 e50; do
    for p in S:$S R:$R0; do
        y=$T/${p#*:}-$a.yuv
        [ -s "$y" ] || "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$R/clips/${p#*:}-$a.mp4" -f rawvideo -pix_fmt yuv420p "$y" \
            >> "$R/log/grain.log" 2>&1 </dev/null || { log "FAILED decode ${p#*:}-$a"; exit 8; }
        gs+=("${p%%:*}$a:1=$y")
    done
done
"$CPU" "$PY" -I tt-project/t1448/grain1448.py series "$GB" "$FIRST" "${gs[@]}" >> "$R/log/grain.log" 2>&1 </dev/null || { log "FAILED grain series"; exit 8; }
for a in ll raw e25 e50; do
    "$CPU" "$PY" -I tt-project/t1448/grain1448.py table "$GB" "S$a" "S$a" "R$a" > "$R/log/grain-$a.txt" 2>&1 </dev/null || { log "FAILED grain table $a"; exit 8; }
done
for a in raw e25 e50; do rm -f "/home/smarton/fasth3/data/t1472/tmp/post/$S-$a.yuv" "/home/smarton/fasth3/data/t1472/tmp/post/$R0-$a.yuv"; done
log "grain done"
echo "post done at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$R/post.done"
log "done"
