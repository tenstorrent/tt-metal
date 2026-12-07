#!/bin/bash
# Task 1418 post step, CPU only (each heavy command through harness/bin/fasth3-cpu; outputs kept, so a rerun resumes).
#   For every arm clip with a record and all its lossless frames: the raw export (x264 veryfast crf 17 mbtree=0, the
#   command the base rows' "-re" clips were made with), the chat's measures on it (first.py, perframe.py on the fur
#   window, bgkept.py, cadence.py, dark.py; read in place with -I), the near-copy measure on the lossless frames, and
#   the frame-difference video (|frame - previous frame| per colour channel x 8, the relayer's filter).
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1418
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1418; R=/home/smarton/fasth3/private/mystic-chili
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg
B=$R/rows/arms; mkdir -p "$B" "$R/clips" "$R/diff" "$R/log"
log() { echo "[post1418 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" | tee -a "$R/log/post.log"; }
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p"
E=$R/log/post.err
exec 9> "$T/post.lock"; flock 9  # one post step at a time (postwatch1418.sh and go1418p.sh both run it)

names() {  # <label>: every clip with a record and all its lossless frames (243 frames at 10 s, 107 at 4 s)
    local j n s
    for j in "$D/out/$1"/$1-*.json; do
        [ -e "$j" ] || continue
        n=$(basename "$j" .json)
        case "$n" in *-ex1-*|*-ex6-*) continue ;; esac  # control scenes: postx1418.sh (the boxes here are the hedgehog's)
        s=$(stat -L -c %s "$D/out/$1/$n.yuv" 2>/dev/null || echo 0)
        case "$n" in *-4-*) [ "$s" = 165666816 ] && echo "$n" ;; *) [ "$s" = 376233984 ] && echo "$n" ;; esac
    done
}
for l in mys m75; do
  for n in $(names $l); do
    y=$D/out/$l/$n.yuv; c=$R/clips/$n-raw.mp4
    [ -s "$c" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -r 24 -an "$R/clips/$n-raw.tmp.mp4" </dev/null 2>> "$E" && mv "$R/clips/$n-raw.tmp.mp4" "$c" || { log "FAILED raw export $n"; continue; }; }
    o="$R/diff/$n-diff.mp4"; [ -s "$o" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -vf "$DIFF" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/diff/$n-diff.tmp.mp4" </dev/null 2>> "$E" && mv "$R/diff/$n-diff.tmp.mp4" "$o" || log "FAILED diff $n"; }
    o="$B/$n.first.txt";   [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/first.py" "$c" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || log "FAILED first $n"; }
    case "$n" in *-4-*) PF=$T/perframe96.py ;; *) PF=$CHAT/perframe.py ;; esac
    o="$B/$n.fur.txt";     [ -s "$o" ] || { env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I "$PF" "$PIC" "$c" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || log "FAILED perframe $n"; }
    o="$B/$n.bg.json";     [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" 2>> "$E" </dev/null | tail -1 > "$o.tmp" && mv "$o.tmp" "$o" || log "FAILED bgkept $n"; }
    o="$B/$n.cadence.txt"; [ -s "$o" ] || { (cd "$R/clips" && "$CPU" "$PY" -I "$CHAT/cadence.py" "$n-raw.mp4" </dev/null 2>> "$E") > "$o.tmp" && mv "$o.tmp" "$o" || log "FAILED cadence $n"; }
    case "$n" in *-4-*) ;; *) o="$B/$n.dark.txt"; [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" > "$o.tmp" 2>> "$E" </dev/null && mv "$o.tmp" "$o" || log "FAILED dark $n"; } ;; esac
    log "measured $n"
  done
  args=(); for n in $(names $l); do args+=("$D/out/$l/$n.yuv"); done
  [ ${#args[@]} -gt 0 ] && { "$CPU" "$PY" -I "$P/t1407/nearcopy1407.py" "$B/nearcopy.jsonl" "${args[@]}" >> "$R/log/nearcopy-arms.log" 2>> "$E" </dev/null || log "FAILED nearcopy $l"; }
done
log "POST DONE: $(ls "$B" | grep -c 'first.txt$') clips measured"
