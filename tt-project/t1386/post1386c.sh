#!/bin/bash
# Task #1392 step 1c (in task #1386's folder): CPU measures of the clips of blx04 job 197 (unit mys1c: served Mystic,
# text-only prompt, seed 44's sign swap; arms base, H = first latent held, S4 = 4 small steps, SE = Euler small pass).
# Per clip: the raw export (x264 veryfast crf 17 mbtree=0 from lossless frames), bgkept.py, perframe.py on the head
# fur window BOX=100,330,320,240 MARGIN=16, first.py (sign-text flicker), swap1386.py (the frame the wall sign starts
# to change); then crops, look sheets and same-noise pair files against the base, and table1386c.py's TABLE.txt.
# usage: post1386c.sh        resumable: what is on disk is not made again. CPU only, each step through fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1386
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give an inherited fasth3-cpu lock back
SRC=${SRC:-/home/smarton/fasth3/data/t1386/out/mys1c}
R=${R:-/home/smarton/fasth3/private/blur-textonly/mystic/swap44/job197}
PAIRS=$R/pairs
START=/home/smarton/fasth3/data/t1386/frames/ex4-first.png
M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py; LK=$T/t1380/look1380.py; SW=$D/swap1386.py
BOX=100,330,320,240; SIGN=20,30,780,260; CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg
mkdir -p "$R"/{clips,bgkept,pf-fur,first,swap,crops,look,log,pairs}
log() { echo "$(date '+%F %T') $*" >> "$R/log/post.log"; }

tool() {    # tool <dir> <env> <script> <clip>: one chat tool on one clip, kept as <dir>/<clip name>.txt
    local o=$R/$1/$(basename "${4%.mp4}").txt pic=$PIC
    [ -s "$o" ] && return 0
    [ "$3" = first.py ] && pic=
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { rm -f "$o.tmp"; log "FAILED $1 $4"; }
}

N=0
for y in "$SRC"/mys1c-*.yuv; do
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
    tool first "T1380=1" first.py "$c"
    o=$R/swap/$n.txt
    [ -s "$o" ] || { env SWAP_EVERY=1 "$CPU" "$PY" -I "$SW" "$c" > "$o.tmp" 2>> "$R/log/swap.err" </dev/null && mv "$o.tmp" "$o" || { rm -f "$o.tmp"; log "FAILED swap $n"; }; }
done
log "clips measured: $N"

for s in 44 42; do
    b=$R/clips/mys1c-ex4s-10-f8r3l-text-s$s-raw.mp4
    L=; [ -s "$b" ] && L="base=$b"
    for a in "H hold=ex4s-10-f8r3l-text-s$s-h" "S4 4 small=ex4s-10-f4r3l-text-s$s" "SE Euler small=ex4s-10-f8r3l-text-s$s-e"; do
        lab=${a%%=*}; c=$R/clips/mys1c-${a#*=}-raw.mp4; k=${lab%% *}
        [ -s "$c" ] || continue
        L="$L|$lab=$c"
        [ -s "$b" ] || continue
        grep -q "\"$k-vs-base-s$s\"" "$R/pairs.jsonl" 2>/dev/null || "$CPU" "$PY" -I "$PX" stats "$R" "$k-vs-base-s$s" "$b" "$c" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED stats $k s$s"
        o=$PAIRS/mystic-textonly-base-vs-$k-s$s.mp4
        [ -s "$o" ] || "$CPU" "$PY" -I "$PX" video "$o" "served Mystic text-only s$s, base" "$b" "served Mystic text-only s$s, arm $lab" "$c" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair video $k s$s"
    done
    [ -n "$L" ] || continue
    IFS='|' read -r -a A <<< "${L#|}"
    o=$R/crops/s$s-fur-f8-24-120.jpg
    [ -s "$o" ] || env CROP_FRAMES=8,24,120 BOX=$BOX ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$START" "$o" "${A[@]}" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED fur crops s$s"
    o=$R/crops/s$s-sign-f12-20-28-60-187.jpg
    [ -s "$o" ] || env CROP_FRAMES=12,20,28,60,187 BOX=$SIGN ZOOM=1 "$CPU" "$PY" -I "$M5" crops "$START" "$o" "${A[@]}" >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED sign crops s$s"
    o=$R/look/s$s-f0-16-24-60-121-187-242.jpg
    [ -s "$o" ] || "$CPU" "$PY" -I "$LK" "$o" 0,16,24,60,121,187,242 448 "${A[@]}" >> "$R/log/look.log" 2>&1 </dev/null || log "FAILED look s$s"
done
"$PY" -I "$D/table1386c.py" "$SRC" "$R" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"
log "post done"
