#!/bin/bash
# Task 1418 post step of the control scenes (RULE-1418-ADDENDUM-CONTROL.txt and its -CRISP addendum), CPU only, each
# heavy command through harness/bin/fasth3-cpu; outputs kept, so a rerun resumes. For every control clip
# (mys-ex1-10-S-s*, mys-ex6-10-S-s*) with a record and all its lossless frames: the raw export (x264 veryfast crf 17
# mbtree=0, as post1418.sh), the frame-difference video, bgkept.py, cadence.py and swim.py of the chat (read in place
# with -I), the near-copy measure on the lossless frames, and on ex1 the sharpness task's crisp.py with the two
# windows of the addendum. Then the table rows/CONTROL.txt (control1418.py). No hedgehog box is used here.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1418
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1418; R=/home/smarton/fasth3/private/mystic-chili
CHAT=/home/smarton/chat-run; CRISP=/home/smarton/fasth3/private/sharp-chili/crisp.py
B=$R/rows/control; mkdir -p "$B" "$R/clips" "$R/diff" "$R/log"
log() { echo "[postx1418 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" | tee -a "$R/log/postx.log"; }
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p"
E=$R/log/postx.err
exec 9> "$T/post.lock"; flock 9  # one post step at a time
names() {
    local j n s
    for j in "$D"/out/mys/mys-ex1-10-S-s*.json "$D"/out/mys/mys-ex6-10-S-s*.json; do
        [ -e "$j" ] || continue
        n=$(basename "$j" .json); s=$(stat -L -c %s "$D/out/mys/$n.yuv" 2>/dev/null || echo 0)
        [ "$s" = 376233984 ] && echo "$n"
    done
}
for n in $(names); do
    y=$D/out/mys/$n.yuv; c=$R/clips/$n-raw.mp4
    [ -s "$c" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -r 24 -an "$R/clips/$n-raw.tmp.mp4" </dev/null 2>> "$E" && mv "$R/clips/$n-raw.tmp.mp4" "$c" || { log "FAILED raw export $n"; continue; }; }
    o="$R/diff/$n-diff.mp4"; [ -s "$o" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$c" -vf "$DIFF" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/diff/$n-diff.tmp.mp4" </dev/null 2>> "$E" && mv "$R/diff/$n-diff.tmp.mp4" "$o" || log "FAILED diff $n"; }
    o="$B/$n.bg.json";     [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" 2>> "$E" </dev/null | tail -1 > "$o.tmp" && [ -s "$o.tmp" ] && mv "$o.tmp" "$o" || log "FAILED bgkept $n"; }
    o="$B/$n.cadence.txt"; [ -s "$o" ] || { (cd "$R/clips" && "$CPU" "$PY" -I "$CHAT/cadence.py" "$n-raw.mp4" </dev/null 2>> "$E") > "$o.tmp" && [ -s "$o.tmp" ] && mv "$o.tmp" "$o" || log "FAILED cadence $n"; }
    o="$B/$n.swim.json";   [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/swim.py" "$c" 2>> "$E" </dev/null | tail -1 > "$o.tmp" && [ -s "$o.tmp" ] && mv "$o.tmp" "$o" || log "FAILED swim $n"; }
    case "$n" in *-ex1-*)
        o="$B/$n.crisp.txt"; [ -s "$o" ] || { env WIN="sign:500,95,440,130;owl:590,530,85,65" "$CPU" "$PY" -I "$CRISP" "$D/frames/ex1-first.png" "$B/crisp-ex1.jsonl" "$n=$c" > "$o.tmp" 2>> "$E" </dev/null && [ -s "$o.tmp" ] && mv "$o.tmp" "$o" || log "FAILED crisp $n"; } ;;
    esac
    log "measured $n"
done
args=(); for n in $(names); do args+=("$D/out/mys/$n.yuv"); done
[ ${#args[@]} -gt 0 ] && { "$CPU" "$PY" -I "$P/t1407/nearcopy1407.py" "$B/nearcopy.jsonl" "${args[@]}" >> "$R/log/nearcopy-control.log" 2>> "$E" </dev/null || log "FAILED nearcopy control"; }
"$PY" -I "$T/control1418.py" > "$R/rows/CONTROL.tmp" 2>> "$E" && mv "$R/rows/CONTROL.tmp" "$R/rows/CONTROL.txt" || log "FAILED table"
log "POSTX DONE: $(ls "$B" | grep -c 'bg.json$') control clips measured"
