#!/usr/bin/env bash
# Task 1537: CPU work on the clips of this task's two render jobs (chain1537.sh: L, then S; 3 ex4s + 3 ex2s clips each).
#   bash post1537.sh           waits for chain1537.done, then every step; a step whose output exists is skipped
#   bash post1537.sh nowait    the same without the wait (a rerun)
# Order, as RULE-pop-L.txt and RULE-pan.txt fix it:
#   1. start noise of L and S per seed, from the records alone            -> noise1537.txt
#   2. hedgehog clips (ex4s): export, pop1535.py rows, tpdip1422.py check -> pop-ex4s.jsonl, tpdip-ex4s.jsonl
#   3. the binding start-pop table, by table1537.py                       -> TABLE-pop-L.txt, pop-verdict.txt
#   4. slow-motion pairs and frame 0/1/2 sheets of the hedgehog clips, S left and L right (made on any verdict)
#   5. seconds per clip of both arms from the records                     -> secs1537.txt
#   6. ONLY when step 3 reads HOLDS: the pan clips (ex2s) are opened: export, frame-difference videos, pair videos,
#      sheets A and B, background rows, detail rows. On MISS or NOT MEASURED no pan clip is opened by this script.
# One process at a time, each through fasth3-cpu (4 threads, nice 19). Clips, pairs and sheets go under $R; rows go
# into this task folder. Progress: post1537.status (one line a step).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; H=$T/t1537
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=${R1537:-/home/smarton/fasth3/private/eros-adapters/round4}     # ledger entry: see NOTES.md
M5=$T/t1345/measure1345.py; BGS=$T/t990/bgstab.py; POP=$T/t1535/pop1535.py; TPD=$T/t1422/tpdip1422.py
EX4=/home/smarton/fasth3/data/t1442/frames/ex4-first.png   # hedgehog start picture: read only
EX2=/home/smarton/fasth3/data/t1460/frames/ex2-first.png   # beach-bar pan, start picture: read only
OUTL=/home/smarton/fasth3/data/t1460/out/L; OUTS=/home/smarton/fasth3/data/t1460/out/srv
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
YUVSIZE=$((243 * 1344 * 768 * 3 / 2)); TREE=74d30a3909cd
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
SL="S (v1t as served, 4 forwards)"; LL="L (v1n + LightX2V, 4 forwards)"
mkdir -p "$R"/{clips,pairs,sheets,log,bgstab,tmp}
exec 9>> "$R/log/post.lock"; flock 9
log() { echo "$(TZ=America/Toronto date '+%F %T %Z') $*" | tee -a "$H/post1537.status"; }
out() { case $1 in L) echo "$OUTL" ;; *) echo "$OUTS" ;; esac; }

if [ "${1:-}" != nowait ]; then
    end=$(($(date +%s) + 6 * 3600))
    while [ ! -s "$H/chain1537.done" ]; do
        [ "$(date +%s)" -lt "$end" ] || { log "END chain1537.done not written after 6 h: nothing measured"; exit 0; }
        sleep 60
    done
fi
[ "$(cat "$H/chain1537.done" 2>/dev/null)" = 0 ] || { log "END the render chain ended with fault $(cat "$H/chain1537.done" 2>/dev/null): nothing measured"; exit 0; }
DATE=$(TZ=America/Toronto date -r "$OUTL/L-ex4s-10-f4-eu-s44.json" +%F 2>/dev/null || echo 2026-12-08)
STAMP="rendered $DATE on blx04, ltx-rt tree $TREE"

export1() {  # export1 <yuv> <picture>: raw export $R/clips/<name>-raw.mp4 (x264 veryfast crf 17, no sharpen)
    local y=$1 n; n=$(basename "$y" .yuv)
    [ -s "$R/clips/$n-raw.mp4" ] && return 0
    [ "$(stat -L -c %s "$y" 2>/dev/null)" = "$YUVSIZE" ] || { log "$n: not 243 frames of 1344x768, left out"; return 1; }
    ln -sfn "$y" "$R/tmp/$n.yuv"
    "$CPU" "$PY" -I "$M5" export "$R/tmp/$n.yuv" "$2" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$R/clips/$n-raw.mp4" ] && log "exported $n" || { log "FAILED export $n"; return 1; }
}
diff1() {  # diff1 <raw mp4> <out diff mp4>: absolute frame difference x8, the same encode as the export
    [ -s "$2" ] && return 0
    "$CPU" ffmpeg -v error -y -threads 4 -i "$1" -vf "$DIFF" $X264 -an "$R/tmp/$(basename "$2")" </dev/null 2>> "$R/log/diff.err" \
        && mv "$R/tmp/$(basename "$2")" "$2" || log "FAILED diff $2"
}

# 1. start noise, from the records alone
"$PY" -I "$H/table1537.py" noise ex4s "$OUTL" "$OUTS" > "$H/noise1537.txt.tmp" 2>> "$R/log/table.err"
"$PY" -I "$H/table1537.py" noise ex2s "$OUTL" "$OUTS" >> "$H/noise1537.txt.tmp" 2>> "$R/log/table.err"
mv "$H/noise1537.txt.tmp" "$H/noise1537.txt"; log "noise: $(grep -c ' same ' "$H/noise1537.txt") of 6 pairs from the same start noise"

# 2. hedgehog clips: export, the start-pop rows on export and lossless frames, the head-dip check
mp4=(); yuv=()
for arm in srv L; do
    for s in 44 42 43; do
        n=$arm-ex4s-10-f4-eu-s$s; y=$(out $arm)/$n.yuv
        export1 "$y" "$EX4" && mp4+=("$R/clips/$n-raw.mp4") && yuv+=("$R/tmp/$n.yuv")
    done
done
if [ ! -s "$H/pop-ex4s.jsonl" ] && [ ${#mp4[@]} -gt 0 ]; then
    "$CPU" "$PY" -I "$POP" "$EX4" "${mp4[@]}" "${yuv[@]}" > "$H/pop-ex4s.jsonl.tmp" 2>> "$R/log/pop.err" </dev/null \
        && mv "$H/pop-ex4s.jsonl.tmp" "$H/pop-ex4s.jsonl" || log "FAILED pop rows"
fi
if [ ! -s "$H/tpdip-ex4s.jsonl" ] && [ ${#yuv[@]} -gt 0 ]; then
    "$CPU" "$PY" -I "$TPD" "$EX4" "${yuv[@]}" > "$H/tpdip-ex4s.jsonl.tmp" 2>> "$R/log/tpdip.err" </dev/null \
        && mv "$H/tpdip-ex4s.jsonl.tmp" "$H/tpdip-ex4s.jsonl" || log "FAILED tpdip rows"
fi

# 3. the binding table
"$PY" -I "$H/table1537.py" pop ex4s "$H/pop-ex4s.jsonl" "$H/tpdip-ex4s.jsonl" "$H/noise1537.txt" > "$H/TABLE-pop-L.txt.tmp" 2>> "$R/log/table.err" \
    && mv "$H/TABLE-pop-L.txt.tmp" "$H/TABLE-pop-L.txt"
V=$(sed -n 's/^VERDICT //p' "$H/TABLE-pop-L.txt" 2>/dev/null | tail -1); V=${V:-NOT MEASURED}
echo "$V" > "$H/pop-verdict.txt"; log "start-pop table written: $V"

# 4. slow-motion pairs (frames 0-24 at 1/8 speed, the head crop at 640x480) and frame 0/1/2 sheets, S left and L right
box="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8"
sub="fontfile=$FONT:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=3:x=8:y=h-26"
cut="trim=end_frame=25,crop=480:360:112:250,scale=640:480:flags=bicubic,format=yuv420p"
sel="select='lt(n\,3)',crop=480:360:112:250,tile=3x1"
for s in 44 42 43; do
    a=$R/clips/srv-ex4s-10-f4-eu-s$s-raw.mp4; b=$R/clips/L-ex4s-10-f4-eu-s$s-raw.mp4
    [ -s "$a" ] && [ -s "$b" ] || { log "seed $s: no hedgehog pair (a clip is missing)"; continue; }
    o=$R/pairs/pop-S-vs-L-s$s-slow8.mp4
    [ -s "$o" ] || { "$CPU" ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex \
        "[0:v]$cut,drawtext=$box:text='$SL  seed $s  frame %{n}',drawtext=$sub:text='$STAMP'[l];[1:v]$cut,drawtext=$box:text='$LL  seed $s  frame %{n}',drawtext=$sub:text='start picture alone, frames 0-24 at 1/8 speed'[r];[l][r]hstack=inputs=2,setpts=8*PTS,fps=24[v]" \
        -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24 -movflags +faststart "$R/tmp/pop-s$s.mp4" </dev/null 2>> "$R/log/pairs.err" \
        && mv "$R/tmp/pop-s$s.mp4" "$o" && log "pair $(basename "$o")" || log "FAILED pair $o"; }
    o=$R/sheets/pop-f012-S-above-L-s$s.jpg
    [ -s "$o" ] || "$CPU" ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex "[0:v]$sel[a];[1:v]$sel[b];[a][b]vstack=inputs=2[v]" \
        -map "[v]" -frames:v 1 -q:v 3 "$o" </dev/null 2>> "$R/log/pairs.err" || log "FAILED sheet $o"
done

# 5. seconds per clip of both arms, from the records of this task's two jobs
JOBS=$(grep -o 'submitted job [0-9]*' "$H/chain1537.log" | awk '{print $3}' | paste -sd,) "$PY" -I "$H/table1537.py" secs "$OUTL" "$OUTS" > "$H/secs1537.txt" 2>> "$R/log/table.err"

# 6. the pan clips, only after a HOLDS of the binding line
if [ "$V" != HOLDS ]; then
    log "END start-pop reads $V: the pan clips stay unopened (RULE-pop-L.txt: stop)"
    exit 0
fi
tile="scale=640:366,format=yuv420p"
: > "$R/tmp/bg-pairs.txt"; mp4=()
for s in 42 43 44; do
    for arm in srv L; do
        n=$arm-ex2s-10-f4-eu-s$s
        export1 "$(out $arm)/$n.yuv" "$EX2" && diff1 "$R/clips/$n-raw.mp4" "$R/clips/$n-diff.mp4" && mp4+=("$R/clips/$n-raw.mp4")
    done
    a=$R/clips/srv-ex2s-10-f4-eu-s$s; b=$R/clips/L-ex2s-10-f4-eu-s$s
    [ -s "$a-diff.mp4" ] && [ -s "$b-diff.mp4" ] || { log "seed $s: no pan pair (a clip is missing)"; continue; }
    echo "s$s $R/tmp/srv-ex2s-10-f4-eu-s$s.yuv $R/tmp/L-ex2s-10-f4-eu-s$s.yuv" >> "$R/tmp/bg-pairs.txt"
    o=$R/pairs/pan-S-vs-L-s$s.mp4   # colour above, its frame difference x8 directly below; S left, L right
    [ -s "$o" ] || { "$CPU" ffmpeg -v error -y -threads 4 -i "$a-raw.mp4" -i "$a-diff.mp4" -i "$b-raw.mp4" -i "$b-diff.mp4" -filter_complex \
        "[0:v]$tile,drawtext=$box:text='$SL  seed $s',drawtext=$sub:text='$STAMP'[lt];[1:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of S'[ld];[2:v]$tile,drawtext=$box:text='$LL  seed $s',drawtext=$sub:text='$STAMP'[rt];[3:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of L'[rd];[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]" \
        -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params mbtree=0 -r 24 -movflags +faststart "$R/tmp/pan-s$s.mp4" </dev/null 2>> "$R/log/pairs.err" \
        && mv "$R/tmp/pan-s$s.mp4" "$o" && log "pair $(basename "$o")" || log "FAILED pair $o"; }
    # sheet A: frames 0 30 .. 240, S's row above L's; sheets B1 and B2: frames 45 60 75 90 and 105 120 150 180 at 640 px a frame
    sheet() {  # sheet <out> <select expression> <scale> <columns>
        [ -s "$1" ] || "$CPU" ffmpeg -v error -y -threads 4 -i "$a-raw.mp4" -i "$b-raw.mp4" -filter_complex \
            "[0:v]select='$2',scale=$3,tile=$4x1[a];[1:v]select='$2',scale=$3,tile=$4x1[b];[a][b]vstack=inputs=2[v]" \
            -map "[v]" -frames:v 1 -q:v 3 "$1" </dev/null 2>> "$R/log/pairs.err" || log "FAILED sheet $1"
    }
    sheet "$R/sheets/pan-A-S-above-L-s$s.jpg" 'not(mod(n\,30))' 320:183 9
    sheet "$R/sheets/pan-B1-S-above-L-s$s.jpg" 'eq(n\,45)+eq(n\,60)+eq(n\,75)+eq(n\,90)' 640:366 4
    sheet "$R/sheets/pan-B2-S-above-L-s$s.jpg" 'eq(n\,105)+eq(n\,120)+eq(n\,150)+eq(n\,180)' 640:366 4
done
log "pan pairs and sheets made"
# line 2: background stability on the lossless frames, S on the dense side
[ -s "$R/bgstab/rows.jsonl" ] || "$CPU" "$PY" -I "$BGS" --pairs "$R/tmp/bg-pairs.txt" --yplane --size 1344x768 --out "$R/bgstab/rows.jsonl" --viz "$R/bgstab" --cell L-ex2s \
    >> "$R/log/bgstab.log" 2>&1 </dev/null || log "FAILED bgstab"
"$PY" -I "$H/table1537.py" bg "$R/bgstab/rows.jsonl" > "$H/TABLE-pan-bg.txt" 2>> "$R/log/table.err"; log "background rows: $(tail -1 "$H/TABLE-pan-bg.txt")"
# line 3: detail at hair scale (perframe.py) and at edge scale (crisp.py band c), whole frame less 16 px; the subject window listed
if [ ${#mp4[@]} -gt 0 ]; then
    [ -s "$H/perframe-ex2s.txt" ] || MARGIN=16 "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py "$EX2" "${mp4[@]}" > "$H/perframe-ex2s.txt" 2>> "$R/log/perframe.err" </dev/null || log "FAILED perframe"
    [ -s "$H/perframe-ex2s-subject.txt" ] || MARGIN=16 BOX=592,80,384,384 "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py "$EX2" "${mp4[@]}" > "$H/perframe-ex2s-subject.txt" 2>> "$R/log/perframe.err" </dev/null || log "FAILED perframe subject"
    log "hair-scale rows written"
    lab=(); for f in "${mp4[@]}"; do n=$(basename "$f" -raw.mp4); lab+=("${n%%-*}-${n##*-}=$f"); done
    [ -s "$H/crisp-ex2s.jsonl" ] || WIN="whole:16,16,1312,736;subject:592,80,384,384" OMP_NUM_THREADS=4 "$CPU" "$PY" -I /home/smarton/fasth3/private/sharp-chili/crisp.py "$EX2" "$H/crisp-ex2s.jsonl" "${lab[@]}" \
        >> "$R/log/crisp.log" 2>&1 </dev/null || log "FAILED crisp"
    log "edge-scale rows written"
fi
log "END all steps"
