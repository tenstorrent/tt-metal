#!/bin/bash
# Task 1407 post step, CPU only (each heavy command through harness/bin/fasth3-cpu; outputs kept, so a rerun resumes).
#   raw export of every clip with lossless frames, both near-copy measures, sulphur's cadence.py on the raw export,
#   bgkept / perframe / first.py of the chat (run in place with -I, nothing written there), pairs with the
#   frame-difference video under each colour video, alley face crops (FACE=x,y,w,h once the window is known), the table.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1407
PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
O=${O:-/home/smarton/fasth3/data/t1407/out/mys}; R=${R:-/home/smarton/fasth3/private/mystic-twopass}
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; M5=$P/t1345/measure1345.py
PICX=/home/smarton/fasth3/data/t1407/frames/ex4-first.png   # 1344x768: the export helper checks the size (the raw arm does not use the picture)
export O R
mkdir -p "$R/clips" "$R/rows" "$R/bg" "$R/pf/fur" "$R/pf/whole" "$R/first" "$R/pairs" "$R/crops" "$R/log"
log() { echo "[post1407 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*" | tee -a "$R/log/post.log"; }

names() {  # every clip with a record and all its lossless frames
    for j in "$O"/mys-*.json; do
        [ -e "$j" ] || continue
        n=$(basename "$j" .json)
        [ "$(stat -L -c %s "$O/$n.yuv" 2>/dev/null || echo 0)" = 376233984 ] && echo "$n"
    done
}
have() { [ -s "$R/clips/mys-$1-raw.mp4" ]; }

# 1. raw export (x264 veryfast crf 17, mbtree=0, no filter, no sharpen)
for n in $(names); do
    [ -s "$R/clips/$n-raw.mp4" ] && continue
    "$CPU" "$PY" -I "$M5" export "$O/$n.yuv" "$PICX" "$R/clips" --arms raw >> "$R/log/export.log" 2>> "$R/log/export.err" </dev/null || log "FAILED raw export $n"
done
log "raw exports: $(ls "$R/clips" | grep -c -- '-raw.mp4$') of $(names | wc -l) clips with frames"

# 2. near-copy measure on the lossless frames (skips clips already in the rows file)
args=(); for n in $(names); do args+=("$O/$n.yuv"); done
[ ${#args[@]} -gt 0 ] && { "$CPU" "$PY" -I "$T/nearcopy1407.py" "$R/rows/nearcopy.jsonl" "${args[@]}" >> "$R/log/nearcopy.log" 2>> "$R/log/nearcopy.err" </dev/null || log "FAILED nearcopy"; }

# 3. sulphur's script on the raw export (one line a clip)
touch "$R/rows/cadence.txt"
for n in $(names); do
    [ -s "$R/clips/$n-raw.mp4" ] || continue
    grep -q "^$n-raw.mp4 " "$R/rows/cadence.txt" && continue
    r=$(cd "$R/clips" && "$CPU" "$PY" -I "$CHAT/cadence.py" "$n-raw.mp4" </dev/null 2>> "$R/log/cadence.err" | grep "^$n" | tail -1)
    [ -n "$r" ] && echo "$r" >> "$R/rows/cadence.txt" || log "FAILED cadence $n"
done

# 4. the chat's measures on the raw export
for n in $(names); do
    c="$R/clips/$n-raw.mp4"; [ -s "$c" ] || continue
    if [ ! -s "$R/bg/$n.json" ]; then
        r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" </dev/null 2>> "$R/log/bg.err" | tail -1)
        case "$r" in \{*) echo "$r" > "$R/bg/$n.json" ;; *) log "FAILED bgkept $n" ;; esac
    fi
    case "$n" in mys-ex4-*) ;; *) continue ;; esac
    for w in "fur:BOX=100,330,320,240 MARGIN=16" "whole:MARGIN=16"; do
        o="$R/pf/${w%%:*}/$n.txt"; [ -s "$o" ] && continue
        env ${w#*:} "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c" > "$o.tmp" 2>> "$R/log/pf.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED perframe ${w%%:*} $n"; rm -f "$o.tmp"; }
    done
    o="$R/first/$n.txt"
    [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/first.py" "$c" > "$o.tmp" 2>> "$R/log/first.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED first.py $n"; rm -f "$o.tmp"; }; }
done

# 5. pairs: one pass as served left, the arm right, the frame-difference video (x8) under each
pair() {  # pair <token left> <label left> <token right> <label right>
    have "$1" && have "$3" || return 0
    o="$R/pairs/pair-$1--vs--${3}.mp4"; [ -s "$o" ] && return 0
    "$CPU" "$PY" -I -B "$T/post1407.py" pair "$o" "$2" "$R/clips/mys-$1-raw.mp4" "$4" "$R/clips/mys-$3-raw.mp4" >> "$R/log/pair.log" 2>> "$R/log/pair.err" </dev/null || log "FAILED pair $1 $3"
}
for s in 42 43 44; do
    e=ex4-10
    pair $e-H14-s$s "one pass 4 as served s$s" $e-H4p-s$s "4+3 LCM picture in prompt s$s"
    pair $e-H14-s$s "one pass 4 as served s$s" $e-H4t-s$s "4+3 LCM text alone s$s"
    pair $e-H14-s$s "one pass 4 as served s$s" $e-H4e-s$s "4+3 Euler picture in prompt s$s"
    pair $e-H14-s$s "one pass 4 as served s$s" $e-H4x-s$s "4+3 Euler text alone s$s"
    pair $e-H1-s$s "one pass 8 as served (text alone) s$s" $e-H3-s$s "8+3 LCM text alone s$s"
    pair $e-H1-s$s "one pass 8 text alone (key 0) s$s" $e-H2-s$s "one pass 8 picture in prompt (key 1) s$s"
done
for s in 6 7 8; do
    e=alley-10
    pair $e-A1-s$s "one pass 4 as served s$s" $e-A2-s$s "4+3 LCM s$s"
    pair $e-A1-s$s "one pass 4 as served s$s" $e-A3-s$s "one pass 8 s$s"
done
pair alley-10-A1-s6 "one pass 4 as served s6" alley-10-Fe-s6 "4+3 Euler s6"
pair alley-10-A1-s6 "one pass 4 as served s6" alley-10-Fb-s6 "4+3 LCM bicubic upscale s6"
pair alley-10-A1-s6 "one pass 4 as served s6" alley-10-Fr2-s6 "4+2 LCM s6"
pair alley-10-A1-s6 "one pass 4 as served s6" alley-10-Fd2-s6 "4+3 LCM refine denoise 0.2 s6"
log "pairs: $(ls "$R/pairs" | grep -c '\.mp4$')"

# 6. alley face crops (2x, frames 120 150 152 154 180), one sheet a seed, once FACE is known
if [ -n "${FACE:-}" ]; then
    for s in 6 7 8; do
        items=()
        for a in A1 A2 A3 Fe Fb Fr2 Fd2; do
            [ -s "$O/mys-alley-10-$a-s$s.yuv" ] && items+=("$a=$O/mys-alley-10-$a-s$s.yuv")
        done
        [ ${#items[@]} -gt 0 ] || continue
        o="$R/crops/face-alley-s$s.png"
        "$CPU" "$PY" -I -B "$T/post1407.py" crops "$o" "$FACE" 120,150,152,154,180 "${items[@]}" >> "$R/log/crops.log" 2>> "$R/log/crops.err" </dev/null || log "FAILED crops s$s"
    done
fi

# 7. the table
"$CPU" "$PY" -I -B "$T/post1407.py" table > "$R/rows/table.txt.tmp" 2>> "$R/log/table.err" </dev/null && mv "$R/rows/table.txt.tmp" "$R/rows/table.txt" || log "FAILED table"
log "done: table $R/rows/table.txt ($(wc -l < "$R/rows/table.txt" 2>/dev/null || echo 0) lines)"
