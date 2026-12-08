#!/usr/bin/env bash
# Task 1523: CPU work on the clips of this task's two device jobs (blx04 jobs 164 and 191).
#   bash post1523.sh            every step; a step whose output exists is skipped, so a rerun resumes
# One process at a time, each through fasth3-cpu (4 threads, nice 19). Writes only under $R.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; H=$T/t1523
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/eros-adapters/round3     # everything this script writes (ledger: see NOTES.md)
M5=$T/t1345/measure1345.py; BGS=$T/t990/bgstab.py
EX4=/home/smarton/fasth3/data/t1442/frames/ex4-first.png   # hedgehog start picture: read only
EX2=/home/smarton/fasth3/data/t1460/frames/ex2-first.png   # beach-bar pan, first picture: read only
OUT2P=/home/smarton/fasth3/data/t1508/out/2pLs3            # job 164's clips: read only
OUTL=/home/smarton/fasth3/data/t1460/out/L                 # job 191's clips: read only
SRVPAN=/home/smarton/fasth3/private/fast-vs-full/headturn/pan/clips   # S on the pan scene (task 1460): read only
SRV2P=/home/smarton/fasth3/private/fast-vs-full/clips                 # served two-pass, trims off (job 537): read only
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
YUVSIZE=$((243 * 1344 * 768 * 3 / 2))
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p "$R"/{clips,pairs,log,bgstab,tmp}
exec 9>> "$R/log/post.lock"; flock 9
log() { echo "$(TZ=America/Toronto date '+%F %T %Z') $*" | tee -a "$R/log/post1523.log"; }

export1() {  # export1 <yuv> <picture>: raw export $R/clips/<name>-raw.mp4 (x264 veryfast crf 17, no sharpen)
    local y=$1 n; n=$(basename "$y" .yuv)
    [ -s "$R/clips/$n-raw.mp4" ] && return 0
    [ "$(stat -L -c %s "$y" 2>/dev/null)" = "$YUVSIZE" ] || { log "$n: not 243 frames of 1344x768, left out"; return 1; }
    ln -sfn "$y" "$R/tmp/$n.yuv"
    "$CPU" "$PY" -I "$M5" export "$R/tmp/$n.yuv" "$2" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$R/clips/$n-raw.mp4" ] && log "exported $n" || { log "FAILED export $n"; return 1; }
}
diff1() {  # diff1 <raw mp4> <out diff mp4>
    [ -s "$2" ] && return 0
    "$CPU" ffmpeg -v error -y -threads 4 -i "$1" -vf "$DIFF" $X264 -an "$R/tmp/$(basename "$2")" </dev/null 2>> "$R/log/diff.err" \
        && mv "$R/tmp/$(basename "$2")" "$2" || log "FAILED diff $2"
}
pairvid() {  # pairvid <out> <left title> <left raw> <left diff> <right title> <right raw> <right diff>
    local o=$1 tmp tile box
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$(basename "$o"); tile="scale=640:366,format=yuv420p"
    box="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8"
    "$CPU" ffmpeg -v error -y -threads 4 -i "$3" -i "$4" -i "$6" -i "$7" -filter_complex \
        "[0:v]$tile,drawtext=$box:text='$2'[lt];[1:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of $2'[ld];[2:v]$tile,drawtext=$box:text='$5'[rt];[3:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of $5'[rd];[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]" \
        -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params mbtree=0 -r 24 -movflags +faststart "$tmp" </dev/null 2>> "$R/log/pairs.err" \
        && mv "$tmp" "$o" && log "pair $(basename "$o")" || { log "FAILED pair video $o"; rm -f "$tmp"; }
}

log "start"
# 1. raw exports and difference videos
for s in 44 42 43; do
    n=2pLs3-ex4s-10-f4r3-2e-s$s; export1 "$OUT2P/$n.yuv" "$EX4" && diff1 "$R/clips/$n-raw.mp4" "$R/clips/$n-diff.mp4"
    n=L-ex2fl-10-f4-eu-s$s;      export1 "$OUTL/$n.yuv" "$EX2" && diff1 "$R/clips/$n-raw.mp4" "$R/clips/$n-diff.mp4"
    diff1 "$SRVPAN/srv-ex2fl-10-f4-eu-s$s-raw.mp4" "$R/clips/srv-ex2fl-10-f4-eu-s$s-diff.mp4"
done

# 2. Line B: chroma gain against the start picture. The verdict row reads the raw export; the lossless frames
#    and the served recipe's raw exports (trims off, FACTS-served.md 3c) are read beside it as a check of the measure.
if [ ! -s "$H/colour-2pLs3.jsonl" ]; then
    a=(); for s in 44 42 43; do a+=("2pLs3-s$s-raw=$R/clips/2pLs3-ex4s-10-f4r3-2e-s$s-raw.mp4"); done
    "$CPU" "$PY" -I "$H/colour1523.py" "$EX4" "$H/colour-2pLs3.jsonl.tmp" "${a[@]}" >> "$R/log/colour.log" 2>&1 </dev/null \
        && mv "$H/colour-2pLs3.jsonl.tmp" "$H/colour-2pLs3.jsonl" || log "FAILED colour 2pLs3"
fi
if [ ! -s "$H/colour-check.jsonl" ]; then
    a=(); for s in 44 42 43; do a+=("2pLs3-s$s-yuv=$OUT2P/2pLs3-ex4s-10-f4r3-2e-s$s.yuv" "served2p-s$s-raw=$SRV2P/v1t-ex4s-10-f8-2p-s$s-raw.mp4"); done
    "$CPU" "$PY" -I "$H/colour1523.py" "$EX4" "$H/colour-check.jsonl.tmp" "${a[@]}" >> "$R/log/colour.log" 2>&1 </dev/null \
        && mv "$H/colour-check.jsonl.tmp" "$H/colour-check.jsonl" || log "FAILED colour check"
fi

# 3. pairs: S left, L right on the pan scene; served two-pass left, 2pLs3 right on the hedgehog start picture
for s in 44 42 43; do
    pairvid "$R/pairs/pan-S-vs-L-s$s.mp4" \
        "S  served 4-forward file  seed $s" "$SRVPAN/srv-ex2fl-10-f4-eu-s$s-raw.mp4" "$R/clips/srv-ex2fl-10-f4-eu-s$s-diff.mp4" \
        "L  50-step file + LightX2V  4 forwards  seed $s" "$R/clips/L-ex2fl-10-f4-eu-s$s-raw.mp4" "$R/clips/L-ex2fl-10-f4-eu-s$s-diff.mp4"
    pairvid "$R/pairs/hedgehog-served2p-vs-2pLs3-s$s.mp4" \
        "served two-pass (8 small + 3 full)  seed $s" "$SRV2P/v1t-ex4s-10-f8-2p-s$s-raw.mp4" "$SRV2P/v1t-ex4s-10-f8-2p-s$s-diff.mp4" \
        "2pLs3 (4 small + 3 full)  seed $s" "$R/clips/2pLs3-ex4s-10-f4r3-2e-s$s-raw.mp4" "$R/clips/2pLs3-ex4s-10-f4r3-2e-s$s-diff.mp4"
done

# 4. background stability on the pan scene: S on the dense side, L the arm (task 1460's reading)
: > "$R/tmp/bg-pairs.txt"
for s in 44 42 43; do
    echo "pan-L-s$s $SRVPAN/srv-ex2fl-10-f4-eu-s$s-raw.mp4 $R/clips/L-ex2fl-10-f4-eu-s$s-raw.mp4" >> "$R/tmp/bg-pairs.txt"
done
"$CPU" "$PY" -I "$BGS" --pairs "$R/tmp/bg-pairs.txt" --out "$R/bgstab/rows.jsonl" --viz "$R/bgstab" --cell L-pan >> "$R/log/bgstab.log" 2>&1 </dev/null \
    || log "FAILED bgstab"
log "end"
