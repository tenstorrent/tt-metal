#!/bin/bash
# postk1441.sh: task 1441's CPU post step for the Euler recheck of task 1418's locked-text cells on the hedgehog scene
# (rule: control2/RULE-ADDENDUM-EULER-RECHECK.txt). Clips: chain c4's nine Euler clips, LK = ex4lk arm Ek (first and last
# picture), LKs = ex4lks arm E, LKN = ex4lkn arm E, seeds 44/42/43. Per clip: the one raw export (x264 veryfast crf 17
# mbtree=0, no filter), a diff video, and the measures of task 1418's rows with the same commands (first.py, perframe.py on
# the fur window, bgkept.py, cadence.py, dark.py, swim.py; chat-run's scripts read only, python -I). Then the near-copy
# measure on the lossless frames, crisp.py band c in ONE call for the Euler clips, task 1418's res_multistep LK clips and
# Chili's locked clips, the look sheets, the 2x crops, the diff sheets, the table and the pair videos.
# Skips what is already there, so a rerun resumes. CPU only, every step through fasth3-cpu.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1441
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1441; D18=/home/smarton/fasth3/data/t1418
M=/home/smarton/fasth3/private/mystic-chili; R=$M/control2; B=$R/rows/euler
CHAT=/home/smarton/chat-run; CRISP=/home/smarton/fasth3/private/sharp-chili/crisp.py
PIC=$CHAT/chili/ex4-first.jpg; PNG=$D18/frames/ex4-first.png; LAST=$D18/frames/ex4-last.png
mkdir -p "$B" "$R/clips" "$R/diff" "$R/look" "$R/log" "$D/tmp"
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p"
E=$R/log/postk.err
log() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a "$R/log/postk.log"; }
exec 9> "$D/tmp/post.lock"; flock 9

yuvs() {
    local y
    for y in "$D"/out/mys/mys-ex4lk-10-Ek-s*.yuv "$D"/out/mys/mys-ex4lks-10-E-s*.yuv "$D"/out/mys/mys-ex4lkn-10-E-s*.yuv; do
        [ -s "${y%.yuv}.json" ] || continue
        [ "$(stat -L -c %s "$y" 2>/dev/null)" = 376233984 ] && echo "$y"
    done
}
step() {  # step <out file> <command...>: stdout to the file, kept only when the command ends clean
    local o=$1; shift
    [ -s "$o" ] && return 0
    "$@" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $(basename "$o")"; rm -f "$o.tmp"; return 1; }
}
full() { [ "$(stat -L -c %s "${1#*=}" 2>/dev/null)" = 376233984 ]; }
have() {  # have <tag=yuv>...: echoes the ones whose clip is whole
    local x; for x in "$@"; do full "$x" && echo "$x"; done
}
made() {  # made <out> <n>: the sheet is there and was made from n clips
    [ -s "$1" ] && [ "$(cat "$1.n" 2>/dev/null)" = "$2" ]
}

args=()
for y in $(yuvs); do
    n=$(basename "$y" .yuv); c=$R/clips/$n-raw.mp4; args+=("$y")
    [ -s "$c" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -r 24 -an "$R/clips/$n-raw.tmp.mp4" </dev/null 2>> "$E" && mv "$R/clips/$n-raw.tmp.mp4" "$c" || { log "FAILED export $n"; continue; }; }
    [ -s "$R/diff/$n-diff.mp4" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -vf "$DIFF" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/diff/$n-diff.tmp.mp4" </dev/null 2>> "$E" && mv "$R/diff/$n-diff.tmp.mp4" "$R/diff/$n-diff.mp4" || log "FAILED diff $n"; }
    step "$B/$n.bg.json" bash -c "'$CPU' '$PY' -I '$CHAT/bgkept.py' '$c' | tail -1"
    step "$B/$n.first.txt" "$CPU" "$PY" -I "$CHAT/first.py" "$c"
    step "$B/$n.fur.txt" env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
    step "$B/$n.cadence.txt" bash -c "cd '$R/clips' && '$CPU' '$PY' -I '$CHAT/cadence.py' '$n-raw.mp4'"
    step "$B/$n.dark.txt" "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
    step "$B/$n.swim.json" bash -c "'$CPU' '$PY' -I '$CHAT/swim.py' '$c' | tail -1"
    log "measured $n"
done
[ ${#args[@]} -gt 0 ] || { log "POSTK1441: no complete clip"; exit 1; }

# the near-copy measure on the lossless frames (C1 = the largest whole-frame change), all clips at once
"$CPU" "$PY" -I "$P/t1407/nearcopy1407.py" "$B/nearcopy.jsonl" "${args[@]}" > "$R/log/nearcopy-euler.log" 2>&1 </dev/null || log "FAILED nearcopy"   # appends; skips the clips it already holds

# crisp.py band c (eyes and quills, its own windows) in one call: Euler clips, task 1418's res_multistep LK clips, Chili's
cr=()
for s in 44 42 43; do
    for x in "E-LK-s$s=$R/clips/mys-ex4lk-10-Ek-s$s-raw.mp4" "R-LK-s$s=$M/clips/mys-ex4lk-10-Sk-s$s-raw.mp4" "chlk-s$s-re=$M/clips/chlk-s$s-re.mp4" \
             "E-LKs-s$s=$R/clips/mys-ex4lks-10-E-s$s-raw.mp4" "E-LKN-s$s=$R/clips/mys-ex4lkn-10-E-s$s-raw.mp4"; do
        [ -s "${x#*=}" ] && cr+=("$x")
    done
done
if [ "$(grep -c . "$B/crisp-recheck.jsonl" 2>/dev/null || true)" != "${#cr[@]}" ]; then
    "$CPU" "$PY" -I "$CRISP" "$PNG" "$B/crisp-recheck.jsonl" "${cr[@]}" > "$B/crisp-recheck.tmp" 2>> "$E" </dev/null && mv "$B/crisp-recheck.tmp" "$B/crisp-recheck.txt" || log "FAILED crisp"
fi
log "near-copy and crisp done ($(grep -c . "$B/crisp-recheck.jsonl" 2>/dev/null) of ${#cr[@]} crisp labels)"

# looks. Per seed: the start picture, then frames 24 / 120 / 200 / 242, one row a clip
sheet() {  # sheet <out.png> <frames> <tag=yuv>...: only the clips that are there
    local o=$1 f=$2 a; shift 2
    mapfile -t a < <(have "$@"); [ ${#a[@]} -gt 0 ] || return 0
    made "$o" ${#a[@]} && return 0
    "$CPU" "$PY" -I "$T/look1441.py" "${o%.png}.tmp.png" "$PNG" "$f" "${a[@]}" 2>> "$E" </dev/null && mv "${o%.png}.tmp.png" "$o" && echo "${#a[@]}" > "$o.n" || log "FAILED sheet $(basename "$o")"
}
crop() {  # crop <out.png> <picture> <x,y,w,h> <scale> <frames> <tag=yuv>...
    local o=$1 p=$2 w=$3 k=$4 f=$5 a; shift 5
    mapfile -t a < <(have "$@"); [ ${#a[@]} -gt 0 ] || return 0
    made "$o" ${#a[@]} && return 0
    "$CPU" "$PY" -I "$T/crop1441.py" crop "${o%.png}.tmp.png" "$p" "$w" "$k" "$f" "${a[@]}" 2>> "$E" </dev/null && mv "${o%.png}.tmp.png" "$o" && echo "${#a[@]}" > "$o.n" || log "FAILED crop $(basename "$o")"
}
dsheet() {  # dsheet <out.png> <peaks.txt> <frames> <tag=yuv>...: the diff pictures, and one line a clip on its largest change
    local o=$1 t=$2 f=$3 a; shift 3
    mapfile -t a < <(have "$@"); [ ${#a[@]} -gt 0 ] || return 0
    made "$o" ${#a[@]} && [ -s "$t" ] && return 0
    "$CPU" "$PY" -I "$T/crop1441.py" diff "${o%.png}.tmp.png" "$f" "${a[@]}" > "$t.tmp" 2>> "$E" </dev/null && mv "${o%.png}.tmp.png" "$o" && mv "$t.tmp" "$t" && echo "${#a[@]}" > "$o.n" || log "FAILED diff sheet $(basename "$o")"
}
eu=(); rm=(); ch=(); lse=(); lsr=(); lne=(); lnr=()
for s in 44 42 43; do
    e="euler-s$s=$D/out/mys/mys-ex4lk-10-Ek-s$s.yuv"; r="res_multistep-s$s=$D18/out/mys/mys-ex4lk-10-Sk-s$s.yuv"; c="chili-s$s=$D18/dec/chlk-s$s.yuv"
    se="LKs-euler-s$s=$D/out/mys/mys-ex4lks-10-E-s$s.yuv"; sr="LKs-res_multistep-s$s=$D18/out/mys/mys-ex4lks-10-S-s$s.yuv"
    ne="LKN-euler-s$s=$D/out/mys/mys-ex4lkn-10-E-s$s.yuv"; nr="LKN-res_multistep-s$s=$D18/out/mys/mys-ex4lkn-10-S-s$s.yuv"
    eu+=("$e"); rm+=("$r"); ch+=("$c"); lse+=("$se"); lsr+=("$sr"); lne+=("$ne"); lnr+=("$nr")
    full "$e" && sheet "$R/look/lk-s$s.png" 24,120,200,242 "$e" "$r" "$c"
    { full "$se" || full "$ne"; } && sheet "$R/look/lks-lkn-s$s.png" 24,120,200,242 "$se" "$sr" "$ne" "$nr"
done
if [ -n "$(have "${eu[@]}")" ]; then
    crop "$R/look/lk-last.png" "$LAST" 0,0,1344,768 0.4 242 "${eu[@]}" "${rm[@]}" "${ch[@]}"       # the last frame against the last picture
    crop "$R/look/eyes-lk.png" "$PNG" 310,395,140,70 2 24,120,200 "${eu[@]}" "${rm[@]}" "${ch[@]}"   # crisp.py's eyes window, 2x, nearest
    crop "$R/look/quill-lk.png" "$PNG" 250,328,200,72 2 24,120,200 "${eu[@]}" "${rm[@]}" "${ch[@]}"  # crisp.py's quill window
    crop "$R/look/sign-lk.png" "$PNG" 60,40,560,260 1 24,120,200 "${eu[@]}" "${ch[@]}"               # the shop sign and the wall above the hedgehog
    dsheet "$R/look/diff-lk.png" "$B/diffpeaks-lk.txt" 24,120,200,242 "${eu[@]}" "${rm[@]}" "${ch[@]}"
fi
[ -n "$(have "${lse[@]}")" ] && dsheet "$R/look/diff-lks.png" "$B/diffpeaks-lks.txt" 24,120,200,242 "${lse[@]}" "${lsr[@]}"
[ -n "$(have "${lne[@]}")" ] && dsheet "$R/look/diff-lkn.png" "$B/diffpeaks-lkn.txt" 24,120,200,242 "${lne[@]}" "${lnr[@]}"
log "look sheets done"

"$PY" -I "$T/recheck1441.py" > "$R/rows/EULER-RECHECK.tmp" 2>> "$E" && mv "$R/rows/EULER-RECHECK.tmp" "$R/rows/EULER-RECHECK.txt" || log "FAILED table"
"$PY" -I "$T/recheck1441.py" samplers > "$R/rows/SAMPLERS-1418.tmp" 2>> "$E" && mv "$R/rows/SAMPLERS-1418.tmp" "$R/rows/SAMPLERS-1418.txt" || log "FAILED sampler list"
log "table written"

# pair videos: colour on top, the diff video under each. Left the Euler clip, right the clip it is set beside
pairvid() {  # pairvid <out.mp4> <colour a> <colour b> <diff a> <diff b>
    local o=$1 a=$2 b=$3 da=$4 db=$5
    [ -s "$o" ] && return 0
    [ -s "$a" ] && [ -s "$b" ] && [ -s "$da" ] && [ -s "$db" ] || return 0
    "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$a" -i "$b" -i "$da" -i "$db" \
        -filter_complex "[0:v]scale=672:384[a];[1:v]scale=672:384[b];[2:v]scale=672:384[c];[3:v]scale=672:384[d];[a][b]hstack[t];[c][d]hstack[u];[t][u]vstack" \
        -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "${o%.mp4}.tmp.mp4" </dev/null 2>> "$E" && mv "${o%.mp4}.tmp.mp4" "$o" || log "FAILED pair video $(basename "$o")"
}
for s in 44 42 43; do
    k=mys-ex4lk-10-Ek-s$s; ks=mys-ex4lks-10-E-s$s; kn=mys-ex4lkn-10-E-s$s
    pairvid "$R/look/lk-euler-vs-chili-s$s.mp4" "$R/clips/$k-raw.mp4" "$M/clips/chlk-s$s-re.mp4" "$R/diff/$k-diff.mp4" "$M/diff/chlk-s$s-re-diff.mp4"
    pairvid "$R/look/lks-vs-lkn-euler-s$s.mp4" "$R/clips/$ks-raw.mp4" "$R/clips/$kn-raw.mp4" "$R/diff/$ks-diff.mp4" "$R/diff/$kn-diff.mp4"
    pairvid "$R/look/lk-euler-vs-res_multistep-s$s.mp4" "$R/clips/$k-raw.mp4" "$M/clips/mys-ex4lk-10-Sk-s$s-raw.mp4" "$R/diff/$k-diff.mp4" "$M/diff/mys-ex4lk-10-Sk-s$s-diff.mp4"
    pairvid "$R/look/lks-euler-vs-res_multistep-s$s.mp4" "$R/clips/$ks-raw.mp4" "$M/clips/mys-ex4lks-10-S-s$s-raw.mp4" "$R/diff/$ks-diff.mp4" "$M/diff/mys-ex4lks-10-S-s$s-diff.mp4"
    pairvid "$R/look/lkn-euler-vs-res_multistep-s$s.mp4" "$R/clips/$kn-raw.mp4" "$M/clips/mys-ex4lkn-10-S-s$s-raw.mp4" "$R/diff/$kn-diff.mp4" "$M/diff/mys-ex4lkn-10-S-s$s-diff.mp4"
done
log "POSTK1441 DONE: $(ls "$B" | grep -c 'bg.json$') of 9 Euler clips measured, $(ls "$R/look" | grep -c '^l.*euler.*mp4$') pair videos"
