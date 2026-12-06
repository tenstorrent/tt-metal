#!/bin/bash
# post1380.sh (task 1380): the CPU post step, safe to run again (what exists is kept).
# Results in /home/smarton/fasth3/private/blur-textonly/t10. Per clip of out/srv (tree request, text-only) and of
# out/full (text-only, every matmul switch at full fidelity): the rule's export (task 1345's: x264 veryfast crf 17
# mbtree=0 from the lossless frames; raw, sharpened beside, as served = tone lift, pin, 8-frame fade), perframe.py on
# the head window and the chest-fur window (raw, sharpened, as served), first.py, dark.py, bgkept.py, task 1334's
# hair-scale and edge-scale rows, the head-drop row (RULE-TEXTONLY H1) and the late-motion row. TT Console's three
# clips are measured the same way. Then 2x crops at frames 8, 24, 120, same-noise pairs with PSNR and PCC, and
# TABLE.txt (table1380.py). chat-run is only read.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
D=/home/smarton/fasth3/data/t1380
R=/home/smarton/fasth3/private/blur-textonly/t10
START=$D/frames/ex4-first.png; LAST=$D/frames/ex4-last.png
M4=$T/t1334/measure1334.py; M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py
HD=$T/t1380/headdrop1380.py; TB=$T/t1380/table1380.py
BOX=100,330,320,240; CHEST=270,520,120,90
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
SEEDS="42 43 44"
ARMS="srv-ex4-10-tree srv-ex4-10-text full-ex4-10-text"
mkdir -p "$R/clips" "$R/log" "$R/crops" "$R/pairs"
log() { echo "[post1380 $(TZ=America/Los_Angeles date +%T)] $*"; }

# tool <folder> <env> <script in chat-run> <clip> [name]: one text file a clip; first.py takes no picture
tool() {
    local o="$R/$1/${5:-$(basename "$4" .mp4)}.txt" pic="$PIC"
    [ -s "$o" ] && return 0
    mkdir -p "$R/$1"
    [ "$3" = first.py ] && pic=
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {
    local o="$R/bgkept/${2:-$(basename "$1" .mp4)}.json" r
    [ -s "$o" ] && return 0
    mkdir -p "$R/bgkept"
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
src_of() {  # the lossless clip of a name, only once its record is on disk
    local n=$1 l=${1%%-*}
    [ -s "$D/out/$l/$n.json" ] && [ -s "$D/out/$l/$n.yuv" ] && echo "$D/out/$l/$n.yuv"
}

HEADS=; MOT=; ROWS4=
for a in $ARMS; do for s in $SEEDS; do
    n=$a-s$s; y=$(src_of "$n") || continue
    [ -n "$y" ] || continue
    if [ ! -s "$R/clips/$n-as8-sharp.mp4" ]; then
        "$CPU" "$PY" -I "$M5" export "$y" "$START" "$R/clips" --arms raw,as8 --sharp >> "$R/log/export.log" 2>&1 </dev/null || log "FAILED export $n"
    fi
    c=$R/clips/$n-raw.mp4
    [ -s "$c" ] || { log "no export of $n"; continue; }
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$c"
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$R/clips/$n-raw-sharp.mp4"
    tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$R/clips/$n-raw-sharp.mp4"
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$R/clips/$n-as8.mp4"
    tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$R/clips/$n-as8.mp4"
    tool first "T1380=1" first.py "$c"
    tool dark "T1380=1" dark.py "$c"
    bg "$c"
    HEADS="$HEADS $n=$c,$y"; MOT="$MOT $n=$c"; ROWS4="$ROWS4 $c"
    log "measured $n"
done; done
for s in $SEEDS; do
    c=$B1/ttc-s$s.mp4; n=ttc-s$s
    [ -s "$c" ] || continue
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$c"
    tool first "T1380=1" first.py "$c"
    tool dark "T1380=1" dark.py "$c"
    bg "$c"
    HEADS="$HEADS $n=$c,-"; MOT="$MOT $n=$c"; ROWS4="$ROWS4 $c"
done
"$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" $HEADS >> "$R/log/headdrop.log" 2>&1 </dev/null || log "FAILED headdrop"
"$CPU" "$PY" -I "$HD" motion "$R/motion.json" $MOT >> "$R/log/headdrop.log" 2>&1 </dev/null || log "FAILED motion"
"$CPU" "$PY" -I "$M4" rows "$R" "$START" "$LAST" $ROWS4 >> "$R/log/rows4.log" 2>&1 </dev/null || log "FAILED measure1334 rows"

# 2x crops of the head window and 4x of the chest fur at frames 8, 24, 120: TT Console, tree request, text-only,
# text-only at full fidelity, one sheet a seed (first tile of a row is the start picture's crop)
for s in $SEEDS; do
    L="console=$B1/ttc-s$s.mp4"
    for a in $ARMS; do
        c=$R/clips/$a-s$s-raw.mp4; [ -s "$c" ] || continue
        case $a in srv-ex4-10-tree) t=tree ;; srv-ex4-10-text) t=text ;; *) t=textfull ;; esac
        L="$L $t=$c"
    done
    k=$(echo "$L" | wc -w)
    for w in head chest; do
        o=$R/crops/$w-s$s-n$k.jpg
        [ -s "$o" ] && continue
        if [ $w = head ]; then e="BOX=$BOX ZOOM=2"; else e="BOX=$CHEST ZOOM=4"; fi
        env CROP_FRAMES=8,24,120 $e "$CPU" "$PY" -I "$M5" crops "$START" "$o" $L >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED crops $w s$s"
    done
done

# same-noise pairs: tree request left, text-only right; text-only left, text-only at full fidelity right
for s in $SEEDS; do
    a=$R/clips/srv-ex4-10-tree-s$s-raw.mp4; b=$R/clips/srv-ex4-10-text-s$s-raw.mp4; c=$R/clips/full-ex4-10-text-s$s-raw.mp4
    if [ -s "$a" ] && [ -s "$b" ]; then
        "$CPU" "$PY" -I "$PX" stats "$R" "text-vs-tree-s$s" "$a" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED stats text-vs-tree s$s"
        [ -s "$R/pairs/tree-vs-text-s$s.mp4" ] || "$CPU" "$PY" -I "$PX" video "$R/pairs/tree-vs-text-s$s.mp4" "tree request (picture in prompt) s$s" "$a" "text-only prompt s$s" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video s$s"
    fi
    if [ -s "$b" ] && [ -s "$c" ]; then
        "$CPU" "$PY" -I "$PX" stats "$R" "full-vs-text-s$s" "$b" "$c" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED stats full-vs-text s$s"
        [ -s "$R/pairs/text-vs-textfull-s$s.mp4" ] || "$CPU" "$PY" -I "$PX" video "$R/pairs/text-vs-textfull-s$s.mp4" "text-only, served switches s$s" "$b" "text-only, full fidelity s$s" "$c" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video full s$s"
    fi
done
[ -s "$TB" ] && "$PY" -I "$TB" "$R" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt"
log "done: $(ls "$R/clips" | grep -c -- '-raw.mp4$') clips exported, $(ls "$R/pairs" 2>/dev/null | grep -c mp4$) pairs"
touch "$R/post.done"
