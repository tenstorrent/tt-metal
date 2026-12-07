#!/bin/bash
# Task 1418 base rows on the pinned clips (first AND last picture given; cb/b5 of the chat, read in place): Chili,
#   served Mystic and TT Console, as delivered and decoded + encoded again with the raw export command ("-re").
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1418
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1418; R=/home/smarton/fasth3/private/mystic-chili
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg
B=$R/rows/basefl; mkdir -p "$B" "$D/dec" "$R/clips" "$R/log"
log() { echo "[base1418b $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" | tee -a "$R/log/basefl.log"; }
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"

measure() {  # measure <tag> <clip.mp4>
    local n=$1 c=$2 o
    [ -s "$c" ] || { log "missing $c"; return; }
    o="$B/$n.first.txt";   [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/first.py" "$c" > "$o.tmp" 2>> "$R/log/basefl.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED first $n"; }
    o="$B/$n.fur.txt";     [ -s "$o" ] || { env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c" > "$o.tmp" 2>> "$R/log/basefl.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED perframe $n"; }
    o="$B/$n.bg.json";     [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" 2>> "$R/log/basefl.err" </dev/null | tail -1 > "$o.tmp" && mv "$o.tmp" "$o" || log "FAILED bgkept $n"; }
    o="$B/$n.cadence.txt"; [ -s "$o" ] || { (cd "$(dirname "$c")" && "$CPU" "$PY" -I "$CHAT/cadence.py" "$(basename "$c")" </dev/null 2>> "$R/log/basefl.err") > "$o.tmp" && mv "$o.tmp" "$o" || log "FAILED cadence $n"; }
    o="$B/$n.dark.txt";    [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" > "$o.tmp" 2>> "$R/log/basefl.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED dark $n"; }
    log "measured $n"
}
reenc() {  # reenc <tag> <clip.mp4>: decode to yuv420p frames, encode again with the raw export command
    local n=$1 c=$2
    [ -s "$D/dec/$n.yuv" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -f rawvideo -pix_fmt yuv420p "$D/dec/$n.yuv.tmp" </dev/null 2>> "$R/log/basefl.err" && mv "$D/dec/$n.yuv.tmp" "$D/dec/$n.yuv" || { log "FAILED decode $n"; return; }; }
    [ -s "$R/clips/$n-re.mp4" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$D/dec/$n.yuv" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -r 24 -an "$R/clips/$n-re.tmp.mp4" </dev/null 2>> "$R/log/basefl.err" && mv "$R/clips/$n-re.tmp.mp4" "$R/clips/$n-re.mp4" || log "FAILED re-encode $n"; }
}
for s in 44 42 43; do
    measure chilifl-s$s "$CHAT/cb/b5/chilil-s$s.mp4"
    measure servedfl-s$s "$CHAT/cb/b5/myl-s$s.mp4"
done
log "first pass done"
for s in 44 42 43; do
    reenc chilifl-s$s "$CHAT/cb/b5/chilil-s$s.mp4"; measure chilifl-s$s-re "$R/clips/chilifl-s$s-re.mp4"
    reenc servedfl-s$s "$CHAT/cb/b5/myl-s$s.mp4"; measure servedfl-s$s-re "$R/clips/servedfl-s$s-re.mp4"
    measure ttcfl-s$s "$CHAT/cb/b5/ttcl-s$s.mp4"
done
args=(); for s in 44 42 43; do for k in chilifl servedfl; do [ -s "$D/dec/$k-s$s.yuv" ] && args+=("$D/dec/$k-s$s.yuv"); done; done
"$CPU" "$PY" -I "$P/t1407/nearcopy1407.py" "$R/rows/basefl/nearcopy.jsonl" "${args[@]}" >> "$R/log/nearcopyfl.log" 2>> "$R/log/basefl.err" </dev/null || log "FAILED nearcopy"
log "BASEFL DONE"
