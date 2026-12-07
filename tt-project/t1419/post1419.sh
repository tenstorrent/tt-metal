#!/bin/bash
# t1419 post step, CPU only, idempotent: run it again whenever more clips exist.
#   bash post1419.sh
# For every finished clip under /home/smarton/fasth3/data/t1419/out/ (lossless <name>.yuv + <name>.json):
#   1. the one export: raw x264 veryfast crf 17 mbtree=0 from the lossless frames, no sharpen, no serving filter
#      (t1345/measure1345.py export --arms raw) -> post/clips/<name>-raw.mp4
#   2. the frame-difference video of that mp4 (frame minus previous, abs per colour channel, x8; the relayer's
#      filter) -> post/clips/<name>-diff.mp4, and the page clip, colour on top and its diff video underneath
#      -> post/clips/<name>-page.mp4
#   3. the measures of RULE (chat-run's scripts, read only, python -I): method.py, first.py, bgkept.py, cadence.py;
#      10 s clips: perframe.py on the fur window and dark.py; 4 s clips: measure1345 rows at frames 0/8/24/96
#   4. the S clips once more under serving's export filter -> post/clips/<name>-srv.mp4 (measured the same way)
#   5. the relayer's clips in /home/smarton/chat-run/cb/b4 (read only) with the same scripts: hf (HyperFlow as
#      served through the front door), ttc (TT Console LightX2V), chili (the nvidia render)
#   6. per shape and seed: 2x crops of the fur window, every arm that exists
# Results: /home/smarton/fasth3/data/t1419/post/. Every CPU step runs through fasth3-cpu. table1419.py reads them.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1419
R=$D/post
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg          # the start picture the chat-run scripts were run with
FR=$D/frames
M5=$T/t1345/measure1345.py
BOX=100,330,320,240
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
SRV='hqdn3d=0.0001:0.0001:6:4.5,unsharp=5:5:0.2:5:5:0'   # serving's export filter for HyperFlow (h3.py read)
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,log,crops,pf-fur,first,dark,bgkept,cadence,method} "$D/tmp"
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post.log"; }

tool() {  # tool <folder> <env> <script in chat-run> <clip> [name]
    local o="$R/$1/${5:-$(basename "$4" .mp4)}.txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py|cadence.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {  # bg <clip> [name]
    local o="$R/bgkept/${2:-$(basename "$1" .mp4)}.json" r
    [ -s "$o" ] && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
method() {  # method <clip> [name]
    local n=${2:-$(basename "$1" .mp4)}
    [ -s "$R/method/$n.json" ] && return 0
    "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" "$R/method/$n.json.tmp" "$1" > "$R/method/$n.txt" 2>> "$R/log/method.err" </dev/null \
        && mv "$R/method/$n.json.tmp" "$R/method/$n.json" || { log "FAILED method $1"; rm -f "$R/method/$n.json.tmp"; }
}
measure() {  # measure <clip.mp4> <frames> [name]
    local c=$1 n=${3:-$(basename "$1" .mp4)} o
    method "$c" "$n"
    tool first "T1419=1" first.py "$c" "$n"
    tool cadence "T1419=1" cadence.py "$c" "$n"
    bg "$c" "$n"
    if [ "$2" -ge 121 ]; then
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c" "$n"
        tool dark "T1419=1" dark.py "$c" "$n"
    else    # 4 s clip (msg 3556): perframe's figures at frames 8 / 24 / 96
        o=$R/pf-fur/$n.txt
        [ -s "$o" ] || { env BOX=$BOX MARGIN=16 FRAMES=0,8,24,96 "$CPU" "$PY" -I "$M5" rows "$PIC" "$c" > "$o.tmp" 2>> "$R/log/pf-fur.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED pf-fur $n"; }
    fi
}

# ---- per clip of ours
for y in "$D"/out/*/*.yuv "$D"/out/*/frames/*.yuv; do
    [ -s "$y" ] || continue
    n=$(basename "$y" .yuv); j=${y%.yuv}.json
    [ -s "$j" ] || j=$(dirname "$(dirname "$y")")/$n.json
    [ -s "$j" ] || continue
    grep -q '"error": "' "$j" && continue
    fr=$(( $(stat -c %s "$y") / (1344 * 768 * 3 / 2) ))
    c=$R/clips/$n-raw.mp4
    if [ ! -s "$c" ]; then
        "$CPU" "$PY" -I "$M5" export "$y" "$FR/ex4-first.png" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; continue; }
        log "exported $n ($fr frames)"
    fi
    if [ ! -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$D/tmp/$n-diff.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$D/tmp/$n-diff.mp4" "$R/clips/$n-diff.mp4" || log "FAILED diff $n"
    fi
    if [ ! -s "$R/clips/$n-page.mp4" ] && [ -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -i "$R/clips/$n-diff.mp4" -filter_complex vstack=inputs=2 $X264 -an "$D/tmp/$n-page.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$D/tmp/$n-page.mp4" "$R/clips/$n-page.mp4" || log "FAILED page $n"
    fi
    measure "$c" "$fr"
    case "$n" in hfs-*)   # the served arm once more under serving's export filter
        v=$R/clips/$n-srv.mp4
        if [ ! -s "$v" ]; then
            "$CPU" ffmpeg -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i "$y" -vf "$SRV" $X264 -an "$D/tmp/$n-srv.mp4" </dev/null 2>> "$R/log/export.log" \
                && mv "$D/tmp/$n-srv.mp4" "$v" || log "FAILED srv export $n"
        fi
        [ -s "$v" ] && measure "$v" "$fr" ;;
    esac
done

# ---- the relayer's clips, read only, same scripts
for s in 44 42 43; do
    for k in hf ttc; do
        [ -s "$CHAT/cb/b4/$k-s$s.mp4" ] && measure "$CHAT/cb/b4/$k-s$s.mp4" 243 "cb-b4-$k-s$s"
    done
    [ -s "$CHAT/cb/b4/page/orig-chili-s$s.mp4" ] && measure "$CHAT/cb/b4/page/orig-chili-s$s.mp4" 243 "cb-b4-chili-s$s"
done

# ---- per shape and seed: 2x crops of the fur window, every arm that exists; redone when an arm was added
for s in 44 42 43; do
    for sh in n107:8,24,96 n243:8,24,120; do
        k=${sh%%:*}
        A=; for p in "main=main-hf-ex4s-$k-f8-a-s$s" "Parshwa=pshah-hf-ex4s-$k-f8-a-s$s" "ltx-rt as served=hfs-ex4s-$k-f8-a-s$s" "speed defaults off=hfo-ex4s-$k-f8-a-s$s"; do
            [ -s "$R/clips/${p#*=}-raw.mp4" ] && A="$A|${p%%=*}=$R/clips/${p#*=}-raw.mp4"
        done
        if [ "$k" = n243 ]; then
            [ -s "$R/clips/lxs-ex4s-n243-f4-a-s$s-raw.mp4" ] && A="$A|LightX2V 4=$R/clips/lxs-ex4s-n243-f4-a-s$s-raw.mp4"
            [ -s "$R/clips/h3-ex4s-10-f49-d-s$s-raw.mp4" ] && A="$A|base H3 50 steps=$R/clips/h3-ex4s-10-f49-d-s$s-raw.mp4"
        fi
        if [ -n "$A" ] && [ "$(cat "$R/crops/$k-s$s.arms" 2>/dev/null)" != "$A" ]; then
            ( IFS='|'; set -- ${A#|}; env CROP_FRAMES=${sh#*:} BOX=$BOX ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex4-first.png" "$R/crops/fur-$k-s$s.jpg" "$@" >> "$R/log/crops.log" 2>&1 </dev/null ) \
                && echo "$A" > "$R/crops/$k-s$s.arms" || log "FAILED crops $k s$s"
        fi
    done
done
log "post done"
