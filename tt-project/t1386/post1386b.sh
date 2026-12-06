#!/bin/bash
# post1386.sh [rows|rest|all]   (task #1386, the coordinator's addition of 19:35 PST 12-05)
# The post step of the text-only on the full-file recipe (step 1b): tree's start-frame request (arm T, "tree") against text-only prompt (arm X,
# "text") from the same noise, hedgehog ex4, 10 s 1344x768, seeds 42/43/44. The clips are blx04 job 156 of task 1380
# (/home/smarton/fasth3/data/t1380/out/mys, read only here). Adapted from tt-project/t1380/post1380b.sh; the rule is
# /home/smarton/fasth3/private/blur-textonly/mystic/RULE-MYSTIC-TEXTONLY.txt, written before any clip was opened.
#   rows: raw export, kept, fur (head, chest), flicker, frame 0 fit, the dynamic_degree list file, table
#   rest: sharpened and as-served exports with their fur rows, head drop, motion correlations, last-frame rows,
#         sound rows, 2x crops, same-noise side-by-side files, strips, table
# Every CPU command goes through harness/bin/fasth3-cpu (one process, 4 threads). chat-run is only read.
set -u
PHASE=${1:-all}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
D=/home/smarton/fasth3/data/t1380
SRC=/home/smarton/fasth3/data/t1386/links1b
R=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile
PAIRS=$R/pairs
STEM=lxf-ex4s-10-f4-2p
log() { echo "[post1386 $PHASE $(TZ=America/Los_Angeles date +%T)] $*"; }
START=$D/frames/ex4-first.png; LAST=$D/frames/ex4-last.png
M4=$T/t1334/measure1334.py; M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py
HD=$T/t1380/headdrop1380.py; MO=$T/t1380/motion1380.py; LK=$T/t1380/look1380.py
SND=$T/t1386/sound1386b.py; TB=$T/t1386/table1386b.py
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
table() { "$PY" -I "$TB" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"; }

if [ "$PHASE" = rows ] || [ "$PHASE" = all ]; then
    : > "$R/vb/list-dd.txt.tmp"
    for a in tree text; do for s in $SEEDS; do
        n=$STEM-$a-s$s; y=$SRC/$n.yuv
        [ -s "$y" ] && [ -s "$SRC/$n.json" ] || { log "no clip $n"; continue; }
        c=$R/clips/$n-raw.mp4
        [ -s "$c" ] || "$CPU" "$PY" -I "$M5" export "$y" "$START" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || log "FAILED export $n"
        [ -s "$c" ] || continue
        echo "$c $n dynamic_degree $R/vb/$n.dd.log" >> "$R/vb/list-dd.txt.tmp"
    done; done
    mv "$R/vb/list-dd.txt.tmp" "$R/vb/list-dd.txt"
    log "raw exports done: $(ls "$R/clips" | grep -c -- '-raw.mp4$') of 6"
    for a in tree text; do for s in $SEEDS; do
        c=$R/clips/$STEM-$a-s$s-raw.mp4
        [ -s "$c" ] || continue
        bg "$c"
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
        tool first "T1380=1" first.py "$c"
        tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$c"
        tool dark "T1380=1" dark.py "$c"
    done; done
    table
    touch "$R/rows.done"
    log "rows done"
fi

if [ "$PHASE" = rest ] || [ "$PHASE" = all ]; then
    HEADS=; MOT=; ROWS4=; SNDS=
    for a in tree text; do for s in $SEEDS; do
        n=$STEM-$a-s$s; y=$SRC/$n.yuv; c=$R/clips/$n-raw.mp4
        [ -s "$c" ] || continue
        if [ ! -s "$R/clips/$n-as8-sharp.mp4" ]; then   # the raw file of phase rows is not written again
            rm -rf "$R/clips/tmp-$n"
            "$CPU" "$PY" -I "$M5" export "$y" "$START" "$R/clips/tmp-$n" --arms raw,as8 --sharp >> "$R/log/export.log" 2>&1 </dev/null || log "FAILED export2 $n"
            for k in raw-sharp as8 as8-sharp; do [ -s "$R/clips/tmp-$n/$n-$k.mp4" ] && mv "$R/clips/tmp-$n/$n-$k.mp4" "$R/clips/$n-$k.mp4"; done
            rm -rf "$R/clips/tmp-$n"
        fi
        for k in raw-sharp as8; do
            [ -s "$R/clips/$n-$k.mp4" ] || continue
            tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$R/clips/$n-$k.mp4"
            tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$R/clips/$n-$k.mp4"
        done
        HEADS="$HEADS $n=$c,$y"; MOT="$MOT $n=$c"; ROWS4="$ROWS4 $c"; SNDS="$SNDS $n=$SRC/$n.aud.npy"
    done; done
    [ -s "$R/headdrop.json" ] || "$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" $HEADS >> "$R/log/headdrop.log" 2>&1 </dev/null || log "FAILED headdrop"
    [ -s "$R/motion2.json" ] || "$CPU" "$PY" -I "$MO" "$R/motion2.json" $MOT >> "$R/log/motion2.log" 2>&1 </dev/null || log "FAILED motion2"
    [ -s "$R/rows.jsonl" ] || "$CPU" "$PY" -I "$M4" rows "$R" "$START" "$LAST" $ROWS4 >> "$R/log/rows.log" 2>&1 </dev/null || log "FAILED rows"
    [ -s "$R/sound.json" ] || "$CPU" "$PY" -I "$SND" "$R/sound.json" $SNDS >> "$R/log/sound.log" 2>&1 </dev/null || log "FAILED sound"
    for s in $SEEDS; do
        a=$R/clips/$STEM-tree-s$s-raw.mp4; b=$R/clips/$STEM-text-s$s-raw.mp4
        [ -s "$a" ] && [ -s "$b" ] || { log "no pair s$s"; continue; }
        o=$R/crops/s$s-f8-24-120.jpg
        [ -s "$o" ] || env CROP_FRAMES=8,24,120 BOX=$BOX ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$START" "$o" "console=$B1/ttc-s$s.mp4" "tree=$a" "text=$b" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED crops s$s"
        o=$R/crops/s$s-chest-f8-24-120.jpg
        [ -s "$o" ] || env CROP_FRAMES=8,24,120 BOX=$CHEST ZOOM=4 "$CPU" "$PY" -I "$M5" crops "$START" "$o" "console=$B1/ttc-s$s.mp4" "tree=$a" "text=$b" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED chest crops s$s"
        grep -q "text-vs-tree-s$s" "$R/pairs.jsonl" 2>/dev/null || "$CPU" "$PY" -I "$PX" stats "$R" "text-vs-tree-s$s" "$a" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED stats s$s"
        o=$PAIRS/mystic-tree-vs-text-s$s.mp4
        [ -s "$o" ] || "$CPU" "$PY" -I "$PX" video "$o" "served Mystic, tree request (picture in prompt) s$s" "$a" "served Mystic, text-only prompt s$s" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video s$s"
        o=$R/look/motion-s$s-f0-60-121-182-242.jpg
        [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,60,121,182,242 640 "tree request s$s=$a" "text-only s$s=$b" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look s$s"
        o=$R/look/motion-strip-s$s.jpg
        [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,22,44,66,88,110,132,154,176,198,220,242 448 "tree request s$s=$a" "text-only s$s=$b" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED strip s$s"
    done
    table
    touch "$R/rest.done"
    log "rest done"
fi
