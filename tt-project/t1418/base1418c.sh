#!/bin/bash
# Task 1418 base rows on Chili's locked-camera re-renders (RULE-1418-ADDENDUM-LOCKED; cb/chstill of the chat, read in
#   place): chlk-s44/42/43 (locked text, rewrite off), chle-s44 (rewrite on), chno-s44 (original text, rewrite off),
#   as delivered and decoded + encoded again with the raw export command ("-re"), their diff videos, and the camera
#   motion of the chat's swim.py on them and on our arms' clips. Rows under rows/basech and rows/swim.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1418
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1418; R=/home/smarton/fasth3/private/mystic-chili
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; CH=$CHAT/cb/chstill
B=$R/rows/basech; W=$R/rows/swim; mkdir -p "$B" "$W" "$D/dec" "$R/clips" "$R/diff" "$R/log"
E=$R/log/basech.err
log() { echo "[base1418c $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" | tee -a "$R/log/basech.log"; }
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'

measure() {  # measure <tag> <clip.mp4>
    local n=$1 c=$2 o
    [ -s "$c" ] || { log "missing $c"; return; }
    o="$B/$n.first.txt";   [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/first.py" "$c" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || log "FAILED first $n"; }
    o="$B/$n.fur.txt";     [ -s "$o" ] || { env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || log "FAILED perframe $n"; }
    o="$B/$n.bg.json";     [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" 2>> "$E" </dev/null | tail -1 > "$o.tmp" && mv "$o.tmp" "$o" || log "FAILED bgkept $n"; }
    o="$B/$n.cadence.txt"; [ -s "$o" ] || { (cd "$(dirname "$c")" && "$CPU" "$PY" -I "$CHAT/cadence.py" "$(basename "$c")" </dev/null 2>> "$E") > "$o.tmp" && mv "$o.tmp" "$o" || log "FAILED cadence $n"; }
    o="$B/$n.dark.txt";    [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || log "FAILED dark $n"; }
    log "measured $n"
}
reenc() {  # reenc <tag> <clip.mp4>: decode to yuv420p frames, encode again with the raw export command, diff video
    local n=$1 c=$2 o
    [ -s "$D/dec/$n.yuv" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -f rawvideo -pix_fmt yuv420p "$D/dec/$n.yuv.tmp" </dev/null 2>> "$E" && mv "$D/dec/$n.yuv.tmp" "$D/dec/$n.yuv" || { log "FAILED decode $n"; return; }; }
    [ -s "$R/clips/$n-re.mp4" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$D/dec/$n.yuv" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -r 24 -an "$R/clips/$n-re.tmp.mp4" </dev/null 2>> "$E" && mv "$R/clips/$n-re.tmp.mp4" "$R/clips/$n-re.mp4" || { log "FAILED encode $n"; return; }; }
    o="$R/diff/$n-re-diff.mp4"; [ -s "$o" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$R/clips/$n-re.mp4" -vf "$DIFF" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/diff/$n-re-diff.tmp.mp4" </dev/null 2>> "$E" && mv "$R/diff/$n-re-diff.tmp.mp4" "$o" || log "FAILED diff $n"; }
}
swim() {  # swim <tag> <clip.mp4>
    local o="$W/$1.json"
    [ -s "$2" ] || return 0
    [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/swim.py" "$2" 2>> "$E" </dev/null | tail -1 > "$o.tmp" && [ -s "$o.tmp" ] && mv "$o.tmp" "$o" || log "FAILED swim $1"; }
}
TAGS="chlk-s44 chlk-s42 chlk-s43 chle-s44 chno-s44"
for t in $TAGS; do reenc $t "$CH/$t.mp4"; measure $t-re "$R/clips/$t-re.mp4"; swim $t "$CH/$t.mp4"; swim $t-re "$R/clips/$t-re.mp4"; done
log "re-encoded rows done"
args=(); for t in $TAGS; do [ -s "$D/dec/$t.yuv" ] && args+=("$D/dec/$t.yuv"); done
"$CPU" "$PY" -I "$P/t1407/nearcopy1407.py" "$B/nearcopy.jsonl" "${args[@]}" >> "$R/log/nearcopych.log" 2>> "$E" </dev/null || log "FAILED nearcopy"
for s in 44 42 43; do
    for a in ex4-10-S ex4nc-10-S ex4st-10-S ex4ncst-10-S ex4-10-H4x ex4fl-10-Sk ex4fs-10-Sk ex4lk-10-Sk ex4lkn-10-S ex4lks-10-S; do swim mys-$a-s$s "$R/clips/mys-$a-s$s-raw.mp4"; done
    swim chili-s$s "$CHAT/cb/b1/chili-s$s.mp4"; swim chilifl-s$s "$CHAT/cb/b5/chilil-s$s.mp4"
    swim served-s$s "$CHAT/cb/b1/my-s$s.mp4"; swim ttc-s$s "$CHAT/cb/b1/ttc-s$s.mp4"
    swim servedfl-s$s "$CHAT/cb/b5/myl-s$s.mp4"; swim ttcfl-s$s "$CHAT/cb/b5/ttcl-s$s.mp4"
done
for t in $TAGS; do measure $t "$CH/$t.mp4"; done
log "BASECH DONE: $(ls "$W" | grep -c 'json$') swim rows"
