#!/bin/bash
# post1380b.sh <shape> (task 1380): the CPU post step of one further shape, safe to run again (what exists is kept).
#   st31  stream (first+last frame), 3 small + 1 full Euler     clips ero-ex4fl-10-f3r1e-{tree,text}-s{42,43,44}
#   st4   stream as served, one pass, 4 Euler forwards          clips ero-ex4fl-10-f4e-...
#   ero4  ErosMax start picture, 4 small + 3 full LCM           clips ero-ex4s-10-f4r3l-...
#   mys8  served Mystic 8 + 3: moved to task 1386 at 19:35 PST 12-05, nothing is measured here
# Results in /home/smarton/fasth3/private/blur-textonly/<shape>; pairs in .../t10/pairs/<shape>/. Per clip: the raw
# export (task 1345's: x264 veryfast crf 17 mbtree=0 from the lossless frames), perframe.py on the head window and the
# chest fur, first.py, dark.py, bgkept.py, the head-drop row, the motion rows (motion1380.py), task 1334's rows (with
# last_psnr and last_luma against the last picture), 2x head crops beside TT Console's, same-noise pairs, look sheets
# and TABLE.txt (shape1380.py). After the last shape (ero4) the dynamic_degree list of all three shapes goes to
# fasth3-score (exabox by itself); shapes.post.done is touched before that. chat-run is only read.
set -u
SHAPE=${1:?shape}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
D=/home/smarton/fasth3/data/t1380
BT=/home/smarton/fasth3/private/blur-textonly
log() { echo "[post1380b $SHAPE $(TZ=America/Los_Angeles date +%T)] $*"; }
case $SHAPE in
st31) STEM=ero-ex4fl-10-f3r1e ;;
st4) STEM=ero-ex4fl-10-f4e ;;
ero4) STEM=ero-ex4s-10-f4r3l ;;
mys8) log "served Mystic moved to task 1386: nothing measured here"; exit 0 ;;
*) echo "unknown shape $SHAPE"; exit 2 ;;
esac
R=$BT/$SHAPE; PAIRS=$BT/t10/pairs/$SHAPE
START=$D/frames/ex4-first.png; LAST=$D/frames/ex4-last.png
M4=$T/t1334/measure1334.py; M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py
HD=$T/t1380/headdrop1380.py; MO=$T/t1380/motion1380.py; LK=$T/t1380/look1380.py; TB=$T/t1380/shape1380.py
BOX=100,330,320,240; CHEST=270,520,120,90
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
SEEDS="42 43 44"
mkdir -p "$R/clips" "$R/log" "$R/crops" "$R/look" "$R/vb" "$PAIRS"

tool() {  # tool <folder> <env> <script in chat-run> <clip>: one text file a clip; first.py takes no picture
    local o="$R/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    mkdir -p "$R/$1"
    [ "$3" = first.py ] && pic=
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {
    local o="$R/bgkept/$(basename "$1" .mp4).json" r
    [ -s "$o" ] && return 0
    mkdir -p "$R/bgkept"
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}

HEADS=; MOT=; ROWS4=; : > "$R/vb/list-dd.txt.tmp"
for a in tree text; do for s in $SEEDS; do
    n=$STEM-$a-s$s; y=$D/out/ero/$n.yuv
    [ -s "$y" ] && [ -s "$D/out/ero/$n.json" ] || { log "no clip $n"; continue; }
    c=$R/clips/$n-raw.mp4
    [ -s "$c" ] || "$CPU" "$PY" -I "$M5" export "$y" "$START" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || log "FAILED export $n"
    [ -s "$c" ] || { log "no export of $n"; continue; }
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$c"
    tool first "T1380=1" first.py "$c"
    tool dark "T1380=1" dark.py "$c"
    bg "$c"
    HEADS="$HEADS $n=$c,$y"; MOT="$MOT $n=$c"; ROWS4="$ROWS4 $c"
    echo "$c $n dynamic_degree $R/vb/$n.dd.log" >> "$R/vb/list-dd.txt.tmp"
    log "measured $n"
done; done
mv "$R/vb/list-dd.txt.tmp" "$R/vb/list-dd.txt"
[ -n "$HEADS" ] || { log "no clip of this shape: nothing to do"; exit 4; }
"$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" $HEADS >> "$R/log/headdrop.log" 2>&1 </dev/null || log "FAILED headdrop"
"$CPU" "$PY" -I "$MO" "$R/motion2.json" $MOT >> "$R/log/motion.log" 2>&1 </dev/null || log "FAILED motion"
"$CPU" "$PY" -I "$M4" rows "$R" "$START" "$LAST" $ROWS4 >> "$R/log/rows4.log" 2>&1 </dev/null || log "FAILED measure1334 rows"

for s in $SEEDS; do
    a=$R/clips/$STEM-tree-s$s-raw.mp4; b=$R/clips/$STEM-text-s$s-raw.mp4
    [ -s "$a" ] && [ -s "$b" ] || continue
    o=$R/crops/head-s$s.jpg
    [ -s "$o" ] || env CROP_FRAMES=8,24,120 BOX=$BOX ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$START" "$o" "console=$B1/ttc-s$s.mp4" "tree=$a" "text=$b" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED crops s$s"
    "$CPU" "$PY" -I "$PX" stats "$R" "text-vs-tree-s$s" "$a" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED stats s$s"
    [ -s "$PAIRS/tree-vs-text-s$s.mp4" ] || "$CPU" "$PY" -I "$PX" video "$PAIRS/tree-vs-text-s$s.mp4" "$SHAPE tree request (picture in prompt) s$s" "$a" "$SHAPE text-only prompt s$s" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video s$s"
    [ -s "$R/look/motion-s$s-f0-60-121-182-242.jpg" ] || "$CPU" "$PY" -I "$LK" "$R/look/motion-s$s-f0-60-121-182-242.jpg" 0,60,121,182,242 640 "tree request s$s=$a" "text-only s$s=$b" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look s$s"
    [ -s "$R/look/motion-strip-s$s.jpg" ] || "$CPU" "$PY" -I "$LK" "$R/look/motion-strip-s$s.jpg" 0,22,44,66,88,110,132,154,176,198,220,242 448 "tree request s$s=$a" "text-only s$s=$b" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED strip s$s"
done
[ -s "$TB" ] && "$PY" -I "$TB" "$SHAPE" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt"
log "done: $(ls "$R/clips" | grep -c -- '-raw.mp4$') clips exported, $(ls "$PAIRS" 2>/dev/null | grep -c mp4$) pairs"
touch "$R/post.done"
if [ $SHAPE = ero4 ]; then   # the last shape: all three shapes' dynamic_degree in one list (beside rows; nothing waits on them)
    touch "$BT/shapes.post.done"
    cat "$BT"/st31/vb/list-dd.txt "$BT"/st4/vb/list-dd.txt "$BT"/ero4/vb/list-dd.txt > "$BT/shapes-dd.txt" 2>/dev/null
    [ -s "$BT/shapes-dd.txt" ] && "$T/harness/bin/fasth3-score" --list "$BT/shapes-dd.txt" >> "$R/log/score.log" 2>&1 </dev/null
    touch "$BT/shapes.dd.done"
    for x in st31 st4 ero4; do "$PY" -I "$TB" $x > "$BT/$x/TABLE.txt.tmp" 2>> "$BT/$x/log/table.err" && mv "$BT/$x/TABLE.txt.tmp" "$BT/$x/TABLE.txt"; done
fi
