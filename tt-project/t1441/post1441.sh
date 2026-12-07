#!/bin/bash
# post1441.sh: task 1441's CPU post step for control2 (RULE.txt in /home/smarton/fasth3/private/mystic-chili/control2).
# Clips: the control2 job's Mystic clips (ex1p = text matched to the picture, ex1 = text as written) and, read only,
# task 1402's base-model clips of the same scene (LightX2V fused file, two passes 4+3 LCM, text as written).
# Per clip: the one raw export (x264 veryfast crf 17 mbtree=0, no filter), a diff video, bgkept.py, cadence.py, swim.py,
# crisp.py, perframe.py on the sign (still-pixel flicker); then the near-copy measure on the lossless frames, the look
# sheets and the table. Skips what is already there, so a rerun resumes. CPU only, every step through fasth3-cpu.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1441
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1441; BASE=/home/smarton/fasth3/data/t1402/out/lxf
R=/home/smarton/fasth3/private/mystic-chili/control2
PIC=/home/smarton/fasth3/data/t1418/frames/ex1-first.png
CHAT=/home/smarton/chat-run; CRISP=/home/smarton/fasth3/private/sharp-chili/crisp.py
B=$R/rows; mkdir -p "$B" "$R/clips" "$R/diff" "$R/look" "$R/log" "$D/tmp"
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p"
SIGN="300,60,660,170"   # the sign region of ex1 (task 1402's STILL window of this scene)
log() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a "$R/log/post.log"; }
exec 9> "$D/tmp/post.lock"; flock 9

yuvs() {
    local y
    for y in "$D"/out/mys/mys-ex1p-10-S-s*.yuv "$D"/out/mys/mys-ex1-10-S-s*.yuv "$D"/out/mys/mys-ex1p-10-E-s*.yuv "$D"/out/mys/mys-ex1-10-E-s*.yuv "$BASE"/lxf-ex1-10-r4text-s*.yuv "$BASE"/lxf-ex1-10-r4tree-s*.yuv; do
        [ -s "${y%.yuv}.json" ] || continue
        [ "$(stat -L -c %s "$y" 2>/dev/null)" = 376233984 ] && echo "$y"
    done
}
step() {  # step <out file> <command...>: stdout to the file, kept only when the command ends clean
    local o=$1; shift
    [ -s "$o" ] && return 0
    "$@" > "$o.tmp" 2>> "$R/log/post.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $(basename "$o")"; rm -f "$o.tmp"; return 1; }
}

args=()
for y in $(yuvs); do
    n=$(basename "$y" .yuv); c=$R/clips/$n-raw.mp4; args+=("$y")
    [ -s "$c" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -r 24 -an "$R/clips/$n-raw.tmp.mp4" </dev/null 2>> "$R/log/post.err" && mv "$R/clips/$n-raw.tmp.mp4" "$c" || { log "FAILED export $n"; continue; }; }
    [ -s "$R/diff/$n-diff.mp4" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -vf "$DIFF" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/diff/$n-diff.tmp.mp4" </dev/null 2>> "$R/log/post.err" && mv "$R/diff/$n-diff.tmp.mp4" "$R/diff/$n-diff.mp4" || log "FAILED diff $n"; }
    step "$B/$n.bg.json" bash -c "'$CPU' '$PY' -I '$CHAT/bgkept.py' '$c' | tail -1"
    step "$B/$n.cadence.txt" bash -c "cd '$R/clips' && '$CPU' '$PY' -I '$CHAT/cadence.py' '$n-raw.mp4'"
    step "$B/$n.swim.json" bash -c "'$CPU' '$PY' -I '$CHAT/swim.py' '$c' | tail -1"
    step "$B/$n.crisp.txt" env WIN="sign:500,95,440,130;owl:590,530,85,65" "$CPU" "$PY" -I "$CRISP" "$PIC" "$B/crisp-ex1.jsonl" "$n=$c"
    step "$B/$n.pf-sign.txt" env BOX="$SIGN" "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
    log "measured $n"
done
[ ${#args[@]} -gt 0 ] || { log "POST1441: no complete clip"; exit 1; }

# the near-copy measure on the lossless frames (C1 = the largest whole-frame change), all clips at once
"$CPU" "$PY" -I "$P/t1407/nearcopy1407.py" "$B/nearcopy.jsonl" "${args[@]}" > "$R/log/nearcopy.log" 2>&1 </dev/null || log "FAILED nearcopy"   # appends; skips the clips it already holds

# looks: per seed, one row a clip, the start picture then frames 0 / 14 / 60 / 120 / 242; the base clips also at 10-20 and 60-110
pairvid() {  # pairvid <out.mp4> <clip a> <clip b>: colour on top, the diff video under each
    local o=$1 a=$2 b=$3
    [ -s "$o" ] && return 0
    [ -s "$R/clips/$a-raw.mp4" ] && [ -s "$R/clips/$b-raw.mp4" ] && [ -s "$R/diff/$a-diff.mp4" ] && [ -s "$R/diff/$b-diff.mp4" ] || return 0
    "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$R/clips/$a-raw.mp4" -i "$R/clips/$b-raw.mp4" -i "$R/diff/$a-diff.mp4" -i "$R/diff/$b-diff.mp4" \
        -filter_complex "[0:v]scale=672:384[a];[1:v]scale=672:384[b];[2:v]scale=672:384[c];[3:v]scale=672:384[d];[a][b]hstack[t];[c][d]hstack[u];[t][u]vstack" \
        -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "${o%.mp4}.tmp.mp4" </dev/null 2>> "$R/log/post.err" && mv "${o%.mp4}.tmp.mp4" "$o" || log "FAILED pair video $(basename "$o")"
}
sheet() {  # sheet <out.png> <frames> <tag=yuv>...: only the clips that are there
    local o=$1 f=$2 a=(); shift 2
    for x in "$@"; do [ "$(stat -L -c %s "${x#*=}" 2>/dev/null)" = 376233984 ] && a+=("$x"); done
    [ ${#a[@]} -gt 0 ] || return 0
    [ -s "$o" ] && [ "$(cat "$o.n" 2>/dev/null)" = "${#a[@]}" ] && return 0
    "$CPU" "$PY" -I "$T/look1441.py" "${o%.png}.tmp.png" "$PIC" "$f" "${a[@]}" 2>> "$R/log/post.err" </dev/null && mv "${o%.png}.tmp.png" "$o" && echo "${#a[@]}" > "$o.n" || log "FAILED sheet $(basename "$o")"
}
for s in 44 42 43; do
    ma="a-matched-s$s=$D/out/mys/mys-ex1p-10-S-s$s.yuv"; mb="b-as-written-s$s=$D/out/mys/mys-ex1-10-S-s$s.yuv"
    bt="base-r4text-s$s=$BASE/lxf-ex1-10-r4text-s$s.yuv"; bk="base-r4tree-s$s=$BASE/lxf-ex1-10-r4tree-s$s.yuv"
    ea="aE-matched-euler-s$s=$D/out/mys/mys-ex1p-10-E-s$s.yuv"; eb="bE-as-written-euler-s$s=$D/out/mys/mys-ex1-10-E-s$s.yuv"
    sheet "$R/look/mys-s$s.png" 0,14,60,120,242 "$ma" "$mb" "$ea" "$eb"
    sheet "$R/look/base-s$s.png" 0,14,60,120,242 "$bt" "$bk"
    sheet "$R/look/base-s$s-f10-20.png" 10,12,14,16,18,20 "$bt" "$bk"
    sheet "$R/look/base-s$s-f60-110.png" 60,70,80,90,100,110 "$bt" "$bk"
    pairvid "$R/look/mys-pair-s$s.mp4" "mys-ex1p-10-S-s$s" "mys-ex1-10-S-s$s"
    pairvid "$R/look/mys-pair-euler-s$s.mp4" "mys-ex1p-10-E-s$s" "mys-ex1-10-E-s$s"
    pairvid "$R/look/base-pair-s$s.mp4" "lxf-ex1-10-r4text-s$s" "lxf-ex1-10-r4tree-s$s"
done

"$PY" -I "$T/control2_1441.py" > "$B/CONTROL2.tmp" 2>> "$R/log/post.err" && mv "$B/CONTROL2.tmp" "$B/CONTROL2.txt" || log "FAILED table"
log "POST1441 DONE: $(ls "$B" | grep -c 'bg.json$') clips measured ($(ls "$B" | grep -c '^mys-.*bg.json$') Mystic, $(ls "$B" | grep -c '^lxf-.*bg.json$') base)"
