#!/bin/bash
# post1400.sh <scene: s1|s2>   (task 1400): the CPU post step of one scene, safe to run again (what exists is kept).
# Results in /home/smarton/fasth3/private/blur-textonly/motion2. Per clip of out/<scene> (tree request, text-only):
# the rule's export (task 1345's: x264 veryfast crf 17 mbtree=0 from the lossless frames, raw), perframe.py on the
# DET window, the second window (s1), the still window (s2) and the whole frame (all MARGIN=16), bgkept.py (s2),
# the frame-difference rows and the moved-window detail rows (measure1400.py), then per seed the same-noise pair
# (tree request left, text-only right, 1280 px, frame difference below) with PSNR and PCC, and a look sheet.
# Ends with ROWS-<scene>.txt (measure1400.py table). chat-run is only read.
set -u
S=${1:?scene s1 or s2}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
D=/home/smarton/fasth3/data/t1400
R=/home/smarton/fasth3/private/blur-textonly/motion2
M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py; LK=$T/t1380/look1380.py; ME=$T/t1400/measure1400.py
CHAT=/home/smarton/chat-run
case $S in
    s1) CASE=ex6;  DET=780,240,220,300; DET2=250,130,220,300; STILL= ;;
    s2) CASE=ex5w; DET=376,112,184,224; DET2=;                STILL=600,16,440,80 ;;
    *) echo "scene s1 or s2" >&2; exit 2 ;;
esac
PIC=$D/frames/$CASE-first.png
SEEDS="42 43 44"
mkdir -p "$R/clips" "$R/log" "$R/pairs" "$R/look" "$R/bg" "$R/vb"
log() { echo "[post1400 $S $(TZ=America/Los_Angeles date +%T)] $*"; }

# pf <window name> <env> <clip>: perframe.py's rows of one clip and window
pf() {
    local o="$R/pf/$S/$1/$(basename "$3" -raw.mp4).txt"
    [ -s "$o" ] && return 0
    mkdir -p "$R/pf/$S/$1"
    env $2 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$3" > "$o.tmp" 2>> "$R/log/pf-$S.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED perframe $1 $3"; rm -f "$o.tmp"; }
}

for s in $SEEDS; do for a in tree text; do
    n=$S-$CASE-10-$a-s$s; y=$D/out/$S/$n.yuv
    [ -s "$D/out/$S/$n.json" ] && [ -s "$y" ] || { log "no clip yet: $n"; continue; }
    c=$R/clips/$n-raw.mp4
    [ -s "$c" ] || "$CPU" "$PY" -I "$M5" export "$y" "$PIC" "$R/clips" --arms raw >> "$R/log/export-$S.log" 2>&1 </dev/null || log "FAILED export $n"
    [ -s "$c" ] || { log "no export of $n"; continue; }
    pf det "BOX=$DET MARGIN=16" "$c"
    pf whole "MARGIN=16" "$c"
    [ -n "$DET2" ] && pf det2 "BOX=$DET2 MARGIN=16" "$c"
    [ -n "$STILL" ] && pf still "BOX=$STILL MARGIN=16" "$c"
    if [ $S = s2 ] && [ ! -s "$R/bg/$n.json" ]; then
        r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
        case "$r" in \{*) echo "$r" > "$R/bg/$n.json" ;; *) log "FAILED bgkept $n" ;; esac
    fi
    log "measured $n"
done; done
"$CPU" "$PY" -I -B "$ME" motion $S >> "$R/log/motion-$S.log" 2>&1 </dev/null || log "FAILED motion"
"$CPU" "$PY" -I -B "$ME" track $S >> "$R/log/track-$S.log" 2>&1 </dev/null || log "FAILED track"

# same-noise pairs (tree request left, text-only right) with PSNR and PCC, and one look sheet a seed
for s in $SEEDS; do
    a=$R/clips/$S-$CASE-10-tree-s$s-raw.mp4; b=$R/clips/$S-$CASE-10-text-s$s-raw.mp4
    [ -s "$a" ] && [ -s "$b" ] || continue
    "$CPU" "$PY" -I "$PX" stats "$R" "$S-s$s" "$a" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED stats s$s"
    o=$R/pairs/$S-tree-vs-text-s$s.mp4
    [ -s "$o" ] || "$CPU" "$PY" -I "$PX" video "$o" "tree request (picture in prompt) $CASE s$s" "$a" "text-only prompt $CASE s$s" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video s$s"
    o=$R/look/$S-s$s.jpg
    [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,40,80,120,160,200,239 448 "tree=$a" "text=$b" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look s$s"
done
"$PY" -I -B "$ME" table $S > "$R/ROWS-$S.txt.tmp" 2>> "$R/log/table.err" && mv "$R/ROWS-$S.txt.tmp" "$R/ROWS-$S.txt" || log "FAILED table"
log "done: $(ls "$R/clips" | grep -c -- "^$S-.*-raw.mp4$") clips exported, $(ls "$R/pairs" 2>/dev/null | grep -c "^$S-.*mp4$") pairs"
# a counted result for the task's obligation clock (inside the detached after-script)
[ -s "$R/ROWS-$S.txt" ] && ttp progress report result --key "t1400-rows-$S" "rows of scene $S without VBench: $R/ROWS-$S.txt" >/dev/null 2>&1 || true
