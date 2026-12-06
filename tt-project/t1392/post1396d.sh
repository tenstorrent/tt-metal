#!/bin/bash
# Task #1396 part D: CPU measures of arm l75 (blx04 job 232: blx04 job 175's full-file recipe with the LightX2V adapter
# at 0.75; rule /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/RULE-L75.txt, never rewritten).
# Waits for the chain's rc file, then per clip: the raw export (x264 veryfast crf 17 mbtree=0 from lossless frames),
# bgkept.py, perframe.py on the head fur window (BOX=100,330,320,240 MARGIN=16) and on the whole frame (MARGIN=16, no
# BOX), first.py; whole-frame rows of the three served Mystic text-only clips (job 156); head drop; pair files (served
# Mystic text-only left), 2x fur crops beside TT Console's, strips and sign sheets for the looks; table1396d.py's TABLE.txt.
# usage: post1396d.sh        resumable: what is on disk is not made again. CPU only, each step through fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1392
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give an inherited fasth3-cpu lock back
SRC=${SRC:-/home/smarton/fasth3/data/t1392/out/v1nm025l75}
R=${R:-/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/l75}
RC=${RC:-$T/state/runs/5028/chain1393d.rc}
SERVED=/home/smarton/fasth3/private/blur-textonly/mystic/clips      # job 156, served Mystic
FULL=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/clips  # job 175, the recipe at 1.0
START=/home/smarton/fasth3/data/t1386/frames/ex4-first.png
M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py; LK=$T/t1380/look1380.py
HD=$T/t1380/headdrop1380.py; MO=$T/t1380/motion1380.py
BOX=100,330,320,240; CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
mkdir -p "$R"/{clips,bgkept,pf-fur,pf-m16,pf-m16-served-text,first,crops,look,log,pairs,vb}
log() { echo "$(date '+%F %T') $*" >> "$R/log/post.log"; }
while [ ! -e "$RC" ]; do sleep 30; done    # the chain of job 232 has ended
log "chain rc $(head -c 20 "$RC")"

tool() {    # tool <dir> <env> <script> <clip>: one chat tool on one clip, kept as <dir>/<clip name>.txt
    local o=$R/$1/$(basename "${4%.mp4}").txt pic=$PIC
    [ -s "$o" ] && return 0
    [ "$3" = first.py ] && pic=
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { rm -f "$o.tmp"; log "FAILED $1 $4"; }
}

N=0; HEADS=; MOT=; : > "$R/vb/list-dd.txt.tmp"
for y in "$SRC"/*.yuv; do
    [ -s "$y" ] || continue
    n=$(basename "${y%.yuv}"); c=$R/clips/$n-raw.mp4; N=$((N + 1))
    [ -s "$c" ] || "$CPU" "$PY" -I "$M5" export "$y" "$START" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || log "FAILED export $n"
    [ -s "$c" ] || continue
    o=$R/bgkept/$n-raw.json
    if [ ! -s "$o" ]; then
        r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
        case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $n" ;; esac
    fi
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool pf-m16 "MARGIN=16" perframe.py "$c"
    tool first "T1380=1" first.py "$c"
    HEADS="$HEADS $n=$c,$y"; MOT="$MOT $n=$c"
    echo "$c $n dynamic_degree $R/vb/$n.dd.log" >> "$R/vb/list-dd.txt.tmp"
done
mv "$R/vb/list-dd.txt.tmp" "$R/vb/list-dd.txt"
log "clips measured: $N"
for s in 42 43 44; do tool pf-m16-served-text "MARGIN=16" perframe.py "$SERVED/mys-ex4s-10-f8r3l-text-s$s-raw.mp4"; done
if [ -n "$HEADS" ]; then
    [ -s "$R/headdrop.json" ] || "$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" $HEADS >> "$R/log/headdrop.log" 2>&1 </dev/null || log "FAILED headdrop"
    [ -s "$R/motion2.json" ] || "$CPU" "$PY" -I "$MO" "$R/motion2.json" $MOT >> "$R/log/motion2.log" 2>&1 </dev/null || log "FAILED motion2"
fi
"$PY" -I "$D/table1396d.py" "$SRC" "$R" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"
log "rows done"

for s in 42 43 44; do
    b=$SERVED/mys-ex4s-10-f8r3l-text-s$s-raw.mp4; f=$FULL/lxf-ex4s-10-f4-2p-tree-s$s-raw.mp4
    for c in "$R"/clips/*-s$s-raw.mp4; do
        [ -s "$c" ] || continue
        o=$R/pairs/mystic-served-textonly-vs-fullfile-l75-s$s.mp4
        [ -s "$o" ] || "$CPU" "$PY" -I "$PX" video "$o" "served Mystic, text-only prompt, s$s" "$b" "Mystic 0.25 on the full ErosMax file, LightX2V at 0.75, s$s" "$c" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video s$s"
        o=$R/crops/s$s-fur-f8-24-120.jpg
        [ -s "$o" ] || env CROP_FRAMES=8,24,120 BOX=$BOX ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$START" "$o" "console=$B1/ttc-s$s.mp4" "served text-only=$b" "full file 1.0=$f" "full file 0.75=$c" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED fur crops s$s"
        o=$R/look/strip-s$s.jpg
        [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,22,44,66,88,110,132,154,176,198,220,242 448 "full file 0.75 s$s=$c" "full file 1.0 s$s=$f" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED strip s$s"
        o=$R/look/sign-s$s-f0-121-242.jpg
        [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,121,242 896 "full file 0.75 s$s=$c" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED sign sheet s$s"
        o=$R/look/motion-s$s-f0-60-121-182-242.jpg
        [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,60,121,182,242 640 "full file 0.75 s$s=$c" "served text-only s$s=$b" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED motion sheet s$s"
    done
done
"$PY" -I "$D/table1396d.py" "$SRC" "$R" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"
log "post done"
