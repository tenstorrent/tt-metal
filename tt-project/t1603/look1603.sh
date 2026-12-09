#!/bin/bash
# Task 1603, CPU only: the picture-measure rows of task 1526 (the calls of t1526/qual1526.sh lines 139-159) for ON/OFF
# pairs of text clips at any of the three frame sizes. One seed a pair.
#   look1603.sh <ON label> <OFF label> <tok>...
#   e.g. look1603.sh flashon-t1603-15 flashoff-t1603-15 mos-z1536x672-n362-f6-t-s44 mos-z768x1344-n362-f6-t-s44
# <tok> names the size and the frames: -z<W>x<H>- (none: 1344x768) and -n<frames>-. Reads the clips
# /home/smarton/fasth3/data/t1526/out/<label>/<label>-<tok>.json and frames/<label>-<tok>.yuv (LOOK_OUT replaces the
# folder). Writes only /home/smarton/fasth3/private/flash/text-rung-shapes/look-<tok>.txt and look/ beside it (LOOK_DST
# replaces the folder). At 1344x768 every tool is run unchanged, as qual1526.sh runs it; at another size the three tools
# that hardcode 1344x768 (steps1429.py, measure1345.py export, pulse1432.py) are run through look1603.py, which imports
# them with W, H overridden. No tool is edited, no clip is scaled or cropped here.
# One fasth3-cpu process at a time. A rerun skips every output that is there (the rows file is written again). A pair
# with a missing file, or in a folder that got a new file within the last minute, is skipped with a log line; a failed
# tool logs "FAILED <what>" and the script goes on (exit 1 at the end). Warm tokens (w*) are refused.
# Launch: nohup bash look1603.sh <ON> <OFF> <tok>... > tt-project/t1603/tmp/look1603.log 2>&1 &
set -u
[ $# -ge 3 ] || { echo "usage: look1603.sh <ON label> <OFF label> <tok>..."; exit 2; }
ON=$1; OFF=$2; shift 2
# LOOK_T, LOOK_PY, LOOK_CPU, LOOK_CHAT and LOOK_FR replace the five paths below (the copy cpu1603.sh stages on the CPU host)
T=${LOOK_T:-/home/smarton/fasth3/tt-metal/tt-project}
PY=${LOOK_PY:-/home/smarton/fasth3/tt-metal/python_env/bin/python}
CPU=${LOOK_CPU:-$T/harness/bin/fasth3-cpu}
CHAT=${LOOK_CHAT:-/home/smarton/chat-run}
PIC=$CHAT/chili/ex4-first.jpg                # method.py wants a picture: its static figures do not use it
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py
FR=${LOOK_FR:-/home/smarton/fasth3/data/t1444/frames}    # ex4-first.png: the picture argument of the raw export (not used by --arms raw)
LK=$T/t1603/look1603.py
OUT=${LOOK_OUT:-/home/smarton/fasth3/data/t1526/out}
DST=${LOOK_DST:-/home/smarton/fasth3/private/flash/text-rung-shapes}
R=$DST/look
[ -d "$OUT/$ON" ] && [ -d "$OUT/$OFF" ] || { echo "no $OUT/$ON or no $OUT/$OFF"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,fr,check,steps,method,cadence,bgkept,pulse,bg,bgviz,valid,log,tmp/exp} || exit 3
fail=0
CMDS=/dev/null
log() { echo "$(TZ=America/Los_Angeles date '+%F %T') $*" | tee -a "$R/log/look.log"; }

# so <kind> <out> <command...>: the command's stdout is the output.
# fo <kind> <out> <command...>: the command writes the file itself, at the argument that holds @TMP@.
# Both: skipped when <out> is there; written under tmp/ and moved; a failure logs FAILED and returns 1. The command
# line goes to $CMDS (with the output's own path), for the header of the rows file.
so() {
    local k=$1 o=$2 t=$SECONDS tmp; shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o")
    echo "$* > $o" >> "$CMDS"
    "$@" > "$tmp" 2>> "$R/log/$k.err" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; log "FAILED $k $(basename "$o")"; fail=1; return 1
}
fo() {
    local k=$1 o=$2 t=$SECONDS tmp a; local -a cmd=(); shift 2
    [ -s "$o" ] && return 0
    tmp=$R/tmp/$k.$(basename "$o"); rm -f "$tmp"
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    a="$*"; echo "${a//@TMP@/$o}" >> "$CMDS"
    "${cmd[@]}" >> "$R/log/$k.log" 2>&1 </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; log "FAILED $k $(basename "$o")"; fail=1; return 1
}
raw() {  # raw <clip name>: -> clips/<name>-raw.mp4; at 1344x768 qual1526.sh's own export line, else look1603.py raw
    local n=$1 t=$SECONDS
    [ -s "$R/clips/$n-raw.mp4" ] && return 0
    if [ "$W.$H" != 1344.768 ]; then
        fo export "$R/clips/$n-raw.mp4" "$CPU" "$PY" -I "$LK" raw "$W" "$H" "$R/fr/$n.yuv" @TMP@; return
    fi
    echo "$CPU $PY -I $M5 export $R/fr/$n.yuv $FR/ex4-first.png $R/tmp/exp --arms raw   (then moved to $R/clips/$n-raw.mp4)" >> "$CMDS"
    "$CPU" "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/tmp/exp" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
        && [ -s "$R/tmp/exp/$n-raw.mp4" ] && mv "$R/tmp/exp/$n-raw.mp4" "$R/clips/$n-raw.mp4" && { log "ok export $n $((SECONDS - t))s"; return 0; }
    rm -f "$R/tmp/exp/$n-raw.mp4"; log "FAILED export $n"; fail=1; return 1
}
settled() {  # settled <label>: no file of the label's folder or of its frames/ is under 60 s old
    local newest
    newest=$(find "$OUT/$1" "$OUT/$1/frames" -maxdepth 1 -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
    [ -n "$newest" ] && [ $(( $(date +%s) - ${newest%.*} )) -ge 60 ]
}
valid() {  # valid <key> <steps1429.py's own output> <S.yuv> <ARM.yuv>: look1603.py steps at 1344x768 against the tool's own JSON
    local key=$1 ref=$2 s=$3 a=$4
    [ -s "$ref" ] || return 0
    grep -q "^$key: " "$R/valid/VALID.txt" 2>/dev/null && return 0
    fo valid "$R/valid/$key.json" "$CPU" "$PY" -I "$LK" steps @TMP@ 1344 768 "$s" "$a" || return 1
    echo "$key: look1603.py steps max_over_median $("$CPU" "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_over_median"], "against steps1429.py", json.load(open(sys.argv[2]))["max_over_median"])' "$R/valid/$key.json" "$ref"), whole JSON $("$CPU" "$PY" -I "$LK" same "$R/valid/$key.json" "$ref")" >> "$R/valid/VALID.txt"
    log "valid $(tail -1 "$R/valid/VALID.txt")"
}

log "look start: ON $ON, OFF $OFF, tokens $*"
# the check of look1603.py's steps against steps1429.py's own stored number (task 1526, flashoff-mo seed 44: 2.028)
V=flashoff-mo-mos-n362-f6-t-s44
if [ -s "$OUT/flashoff-mo/frames/$V.yuv" ]; then
    ln -sf "$OUT/flashoff-mo/frames/$V.yuv" "$R/fr/$V.yuv"; ln -sf "$OUT/flashoff-mo/frames/$V.audio.npy" "$R/fr/$V.aud.npy"
    valid "t1526-$V" /home/smarton/fasth3/data/t1526/post/flashon-mo-vs-flashoff-mo/steps/$V.json "$R/fr/$V.yuv" "$R/fr/$V.yuv"
fi

for k in "$@"; do
    case $k in w*) log "skip $k: a warm-up token"; continue ;; esac
    W=1344; H=768; F=f6
    [[ $k =~ -z([0-9]+)x([0-9]+)- ]] && { W=${BASH_REMATCH[1]}; H=${BASH_REMATCH[2]}; }
    [[ $k =~ -n([0-9]+)- ]] && N=${BASH_REMATCH[1]} || { log "skip $k: no -n<frames>- in the token"; fail=1; continue; }
    [[ $k =~ -(f[0-9]+)- ]] && F=${BASH_REMATCH[1]}
    d=$OFF-$k; p=$ON-$k
    miss=
    for x in "$OFF/$d.json" "$OFF/frames/$d.yuv" "$ON/$p.json" "$ON/frames/$p.yuv"; do [ -s "$OUT/$x" ] || miss="$miss $x"; done
    [ -z "$miss" ] || { log "skip $k: missing$miss"; fail=1; continue; }
    settled "$ON" && settled "$OFF" || { log "skip $k: a file under $ON or $OFF is under 60 s old (its job may still write)"; fail=1; continue; }
    CMDS=$R/log/$ON-vs-$OFF-$k.cmds
    log "pair $k: ${W}x$H, $N frames, ON $p, OFF $d"
    # width, height and frame count of both clips, from the file itself, before any measure
    so check "$R/check/$d.json" "$CPU" "$PY" -I "$LK" check "$W" "$H" "$N" "$OUT/$OFF/frames/$d.yuv" "$OUT/$OFF/$d.json" \
        && so check "$R/check/$p.json" "$CPU" "$PY" -I "$LK" check "$W" "$H" "$N" "$OUT/$ON/frames/$p.yuv" "$OUT/$ON/$p.json" \
        || { log "skip $k: the size check failed (log/check.err)"; continue; }
    # frames and sound under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
    for a in "$OFF" "$ON"; do ln -sf "$OUT/$a/frames/$a-$k.yuv" "$R/fr/$a-$k.yuv"; ln -sf "$OUT/$a/frames/$a-$k.audio.npy" "$R/fr/$a-$k.aud.npy"; done
    # frame steps (line 8's hitch): OFF against itself, ON against OFF
    if [ "$W.$H" = 1344.768 ]; then
        fo steps "$R/steps/$d.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$d.yuv" - -
        fo steps "$R/steps/$p.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$R/fr/$d.yuv" "$R/fr/$p.yuv" - -
        valid "$d" "$R/steps/$d.json" "$R/fr/$d.yuv" "$R/fr/$d.yuv"
        valid "$p" "$R/steps/$p.json" "$R/fr/$d.yuv" "$R/fr/$p.yuv"
    else
        fo steps "$R/steps/$d.json" "$CPU" "$PY" -I "$LK" steps @TMP@ "$W" "$H" "$R/fr/$d.yuv" "$R/fr/$d.yuv"
        fo steps "$R/steps/$p.json" "$CPU" "$PY" -I "$LK" steps @TMP@ "$W" "$H" "$R/fr/$d.yuv" "$R/fr/$p.yuv"
    fi
    if raw "$d" && raw "$p"; then
        cd=$R/clips/$d-raw.mp4; cp=$R/clips/$p-raw.mp4
        for n in "$d" "$p"; do
            c=$R/clips/$n-raw.mp4
            echo "$n|HyperFlow Flash ${n%%-*} $F|${F#f}|$c" > "$R/tmp/pulse.$n.list"
            if [ "$W.$H" = 1344.768 ]; then
                fo pulse "$R/pulse/$n.jsonl" "$CPU" "$PY" -I "$PULSE" read @TMP@ "$R/tmp/pulse.$n.list"
            else
                fo pulse "$R/pulse/$n.jsonl" "$CPU" "$PY" -I "$LK" pulse "$W" "$H" @TMP@ "$R/tmp/pulse.$n.list"
            fi
            so cadence "$R/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
            fo method "$R/method/$n-raw.json" "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
            so bgkept "$R/bgkept/$n-raw.json" "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c"
        done
        # bgstab: the base (OFF) first, the arm (ON) second, as qual1526.sh's "$k $cd $cp"
        echo "$k $cd $cp" > "$R/tmp/bg.$ON-vs-$OFF-$k.pairs"
        fo bg "$R/bg/$ON-vs-$OFF-$k.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$R/tmp/bg.$ON-vs-$OFF-$k.pairs" --out @TMP@ --viz "$R/bgviz"
    fi
    "$CPU" "$PY" -I "$LK" table "$R" "$k" "$W" "$H" "$N" "$ON" "$OFF" > "$R/tmp/look-$k.txt" 2>> "$R/log/table.err" </dev/null \
        && [ -s "$R/tmp/look-$k.txt" ] && mv "$R/tmp/look-$k.txt" "$DST/look-$k.txt" && log "rows: $DST/look-$k.txt" || { log "FAILED table $k"; fail=1; }
done
log "look done: ON $ON, OFF $OFF, fail=$fail"
exit $fail
