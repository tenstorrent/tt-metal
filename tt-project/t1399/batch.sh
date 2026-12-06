#!/bin/bash
# t1399: serving's export steps on both arms' lossless frames, then the chat-run measures on raw, as-served and
# TT Console clips. CPU only. Run each stage as one `harness/bin/fasth3-cpu bash tt-project/t1399/batch.sh <stage>`
# (the commands inside are plain: they inherit its niceness, CPUs and thread cap). Finished outputs are skipped.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
A=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/asserved
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
START=/home/smarton/fasth3/data/t1386/frames/ex4-first.png      # the start picture both arms' jobs were given
FF_YUV=/home/smarton/fasth3/data/t1386/out/v1nm025lx; FF_RAW=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/clips
TX_YUV=/home/smarton/fasth3/data/t1380/out/mys;       TX_RAW=/home/smarton/fasth3/private/blur-textonly/mystic/clips
BOX=100,330,320,240
mkdir -p "$A/clips" "$A/log"
log() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a "$A/log/batch.log"; }

clips() {   # every clip the rows read
    for s in 42 43 44; do
        echo "$FF_RAW/lxf-ex4s-10-f4-2p-tree-s$s-raw.mp4";   echo "$A/clips/lxf-ex4s-10-f4-2p-tree-s$s-asserved.mp4"
        echo "$TX_RAW/mys-ex4s-10-f8r3l-text-s$s-raw.mp4";   echo "$A/clips/mys-ex4s-10-f8r3l-text-s$s-asserved.mp4"
        echo "$B1/ttc-s$s.mp4"
    done
}

tool() {  # tool <folder> <env> <script in chat-run> <clip>
    local o="$A/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    mkdir -p "$A/$1"; [ "$3" = perframe.py ] || pic=
    if env $2 "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$A/log/$1.err" </dev/null; then mv "$o.tmp" "$o"
    else log "FAILED $1 $4"; rm -f "$o.tmp"; fi
}

case "${1:-}" in
export)
    args=()
    for s in 42 43 44; do
        args+=("$FF_YUV/v1nm025lx-ex4s-10-f4-2p-s$s.yuv=$A/clips/lxf-ex4s-10-f4-2p-tree-s$s-asserved.mp4")
        args+=("$TX_YUV/mys-ex4s-10-f8r3l-text-s$s.yuv=$A/clips/mys-ex4s-10-f8r3l-text-s$s-asserved.mp4")
    done
    "$PY" -I "$T/t1399/asserved.py" show > "$A/serving-steps.json" || { log "FAILED show"; exit 1; }
    "$PY" -I "$T/t1399/asserved.py" export "$START" "$A/export.jsonl" "${args[@]}" 2>> "$A/log/export.err" \
        | tee -a "$A/log/batch.log" || { log "FAILED export"; exit 1; }
    log "export done" ;;
runs)
    "$PY" -I "$T/t1399/asserved.py" runs "$START" "$FF_YUV/v1nm025lx-ex4s-10-f4-2p-s42.yuv" | tee "$A/runs-check.json" ;;
measure)
    clips | while read -r c; do
        [ -s "$c" ] || { log "MISSING $c"; continue; }
        tool pf-head  "BOX=$BOX MARGIN=16" perframe.py "$c"
        tool pf-whole "MARGIN=16"          perframe.py "$c"
        tool first    "T1380=1"            first.py    "$c"
        tool bgkept   "T1399=1"            bgkept.py   "$c"
    done
    log "measure pass ended: $(ls "$A"/pf-head "$A"/pf-whole "$A"/first "$A"/bgkept 2>/dev/null | grep -c '\.txt$') of 60 outputs" ;;
pairs)  # first pass (PSNR / PCC, luma): the arms against each other as served, and each arm as served against its raw export
    for s in 42 43 44; do
        r="$A/clips/lxf-ex4s-10-f4-2p-tree-s$s-asserved.mp4"; t="$A/clips/mys-ex4s-10-f8r3l-text-s$s-asserved.mp4"
        grep -q "recipe-vs-text-asserved-s$s" "$A/pairs.jsonl" 2>/dev/null || "$PY" -I "$T/t1361/pairs1361.py" stats "$A" "recipe-vs-text-asserved-s$s" "$t" "$r"
        grep -q "recipe-asserved-vs-raw-s$s" "$A/pairs.jsonl" 2>/dev/null || "$PY" -I "$T/t1361/pairs1361.py" stats "$A" "recipe-asserved-vs-raw-s$s" "$FF_RAW/lxf-ex4s-10-f4-2p-tree-s$s-raw.mp4" "$r"
        grep -q "text-asserved-vs-raw-s$s" "$A/pairs.jsonl" 2>/dev/null || "$PY" -I "$T/t1361/pairs1361.py" stats "$A" "text-asserved-vs-raw-s$s" "$TX_RAW/mys-ex4s-10-f8r3l-text-s$s-raw.mp4" "$t"
    done
    ;;
look)   # 2x head crops at 8 / 24 / 120 and one frame-120 full-frame pair per seed, both arms as served
    mkdir -p "$A/crops" "$A/look"
    for s in 42 43 44; do
        r="$A/clips/lxf-ex4s-10-f4-2p-tree-s$s-asserved.mp4"; t="$A/clips/mys-ex4s-10-f8r3l-text-s$s-asserved.mp4"
        [ -s "$A/crops/head-s$s.png" ] || env CROP_FRAMES=8,24,120 BOX=$BOX ZOOM=2 "$PY" -I "$T/t1345/measure1345.py" crops \
            "$START" "$A/crops/head-s$s.png" "recipe=$r" "text=$t" "console=$B1/ttc-s$s.mp4"
        [ -s "$A/look/f120-s$s.png" ] || ffmpeg -y -v error -threads 4 -i "$r" -i "$t" -filter_complex \
            "[0:v]select=eq(n\\,120)[a];[1:v]select=eq(n\\,120)[b];[a][b]hstack" -frames:v 1 "$A/look/f120-s$s.png"
    done
    ls -la "$A/crops" "$A/look" ;;
*) echo "usage: batch.sh export|runs|measure|look"; exit 2 ;;
esac
