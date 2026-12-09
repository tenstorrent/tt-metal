#!/bin/bash
# Task 1574 (from t1526/qual1526.sh and, for the first-keyframe cell, t1488/qual1488.sh), CPU only: the picture rows of
# /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt for the two HyperFlow Flash 10 s cells. For each cell (text,
# first keyframe) and seed, each of {the base with the driver's own rung (2b / 2e), ON (2c / 2f), DENSE2} against OFF
# (2a / 2d) from the same start noise: the first pass, the tools' rows, bgstab, and for looking a labelled side-by-side
# pair (OFF left, arm right), the page (the pair over each clip's own frame-step video x8), arm minus OFF x8, 2x crops.
#   bash qual1574.sh            (no arguments; labels, root and output: lib1574.py's environment, T1574_*)
# Writes <out>/QUAL-1574.txt and QUAL-1574.json (qualtab1574.py table), <out>/pairs1574/ (the pairs; work/ = the tools'
# outputs and the log) and <out>/vb-1574.list for `fasth3-score --list`. It never starts a score.
# Every command goes through fasth3-cpu itself, one process at a time (call this script plainly, or detached with
# ttp detach --cores 4 qual1574 -- bash .../qual1574.sh). A rerun skips every output that is there; a clip rendered
# again (another frames or audio sha256) has its outputs made again; a case missing in an arm is skipped with a log
# line; a failed tool logs "FAILED <what>" and the script goes on (exit 1 at the end). Warm clips (w*) are never read.
# SAME bytes: an arm clip whose frames_sha256 and audio_sha256 are OFF's, or an arm's measured before it, is not
# measured again: work/same/<clip>.txt names the twin and the table reads the twin's rows.
# T1574_ONLY=<shell pattern on cell:arm:sSEED, e.g. 'first:*:s44'> keeps the measuring to the matching pairs (a test).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg                # the start picture the chat-run scripts were run with
SC=/home/smarton/fasth3/private/sharp-chili
M5=$T/t1345/measure1345.py
PULSE=$T/t1438/pulse1432.py
FR=/home/smarton/fasth3/data/t1444/frames    # ex4-first.png: the first-keyframe cell's start picture
BOX=100,330,320,240
ONLY=${T1574_ONLY:-}
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X8='lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
DIFF="format=gbrp,tblend=all_mode=difference,$X8"
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
eval "$("$CPU" "$PY" -I "$D/lib1574.py" sh)"
[ -n "${OUTD:-}" ] && [ -n "${ROOT:-}" ] || { echo "lib1574.py sh gave no settings"; exit 2; }
OUT=$ROOT/out; P=$OUTD/pairs1574; W=$P/work
[ -d "$OUT" ] || { echo "no $OUT"; exit 2; }
mkdir -p "$W"/{clips,fr,first,steps,method,cadence,pf-fur,dark,bgkept,pulse,bg,bgviz,look,same,stamp,log,tmp/exp} || exit 3
fail=0
log() { echo "$(TZ=America/New_York date '+%F %T') $*" | tee -a "$W/log/qual.log"; }

# so <kind> <out> <command...>: the command's stdout is the output.
# fo <kind> <out> <command...>: the command writes the file itself, at the argument that holds @TMP@.
# Both: skipped when <out> is there; written under tmp/ and moved; a failure logs FAILED and returns 1.
so() {
    local k=$1 o=$2 t=$SECONDS tmp; shift 2
    [ -s "$o" ] && return 0
    tmp=$W/tmp/$k.$(basename "$o")
    "$@" > "$tmp" 2>> "$W/log/$k.err" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; log "FAILED $k $(basename "$o")"; fail=1; return 1
}
fo() {
    local k=$1 o=$2 t=$SECONDS tmp a; local -a cmd=(); shift 2
    [ -s "$o" ] && return 0
    tmp=$W/tmp/$k.$(basename "$o"); rm -f "$tmp"
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    "${cmd[@]}" >> "$W/log/$k.log" 2>&1 </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { log "ok $k $(basename "$o") $((SECONDS - t))s"; return 0; }
    rm -f "$tmp"; log "FAILED $k $(basename "$o")"; fail=1; return 1
}
raw() {  # raw <clip name>: the one export line of every clip (measure1345.py export --arms raw) -> clips/<name>-raw.mp4
    local n=$1 t=$SECONDS
    [ -s "$W/clips/$n-raw.mp4" ] && return 0
    "$CPU" "$PY" -I "$M5" export "$W/fr/$n.yuv" "$FR/ex4-first.png" "$W/tmp/exp" --arms raw >> "$W/log/export.log" 2>&1 </dev/null \
        && [ -s "$W/tmp/exp/$n-raw.mp4" ] && mv "$W/tmp/exp/$n-raw.mp4" "$W/clips/$n-raw.mp4" && { log "ok export $n $((SECONDS - t))s"; return 0; }
    rm -f "$W/tmp/exp/$n-raw.mp4"; log "FAILED export $n"; fail=1; return 1
}
sha() {  # sha <clip json>: the record's frames and audio sha256 ("<frames> <audio>"), read without Python
    local f a
    f=$(grep -o '"frames_sha256": *"[0-9a-f]*"' "$1" 2>/dev/null | head -1 | cut -d'"' -f4)
    a=$(grep -o '"audio_sha256": *"[0-9a-f]*"' "$1" 2>/dev/null | head -1 | cut -d'"' -f4)
    echo "${f:-none} ${a:-none}"
}
stale() {  # stale <clip name> <its bytes now>: outputs made from another render of the clip are removed
    local n=$1 now=$2 f=$W/stamp/$1
    if [ -f "$f" ] && [ "$(cat "$f")" != "$now" ]; then
        log "rendered again: $n (outputs of the old bytes removed)"
        rm -f "$W"/{clips,method,cadence,pf-fur,dark,bgkept}/"$n"-raw.* "$W/pulse/$n.jsonl" "$W/look/$n-diff.mp4" \
            "$W"/{first,steps,bg,same}/"$n".* "$W/bgviz/$n".*
    fi
    echo "$now" > "$f"
}

log "qual start: root $ROOT, out $OUTD${ONLY:+, only $ONLY}"
: > "$W/tmp/vb.list"
for cell in text first; do
if [ $cell = text ]; then tok=$TT; DN=$OFF; ARMS="ld:$LD on:$H1 s:$S"; first=-
else tok=$TK; DN=$OFFK; ARMS="ld:$LDK on:$H2 s:$SK"; first=$FR/ex4-first.png; fi
F=$(echo "$tok" | grep -o -- '-f[0-9]*' | head -1); F=${F#-}; F=${F:-f6}
case $tok in *-n124-*) TF=8,24,60,120 ;; *-n243-*) TF=8,24,60,120,180,235 ;; *) TF=8,24,60,120,180,235,300,355 ;; esac
for s in $SEEDS; do
    k=$tok-s$s; d=$DN-$k; seen=; b=$P/$cell-s$s
    hd=$(sha "$OUT/$DN/$d.json")
    for as in $ARMS; do
        a=${as%%:*}; SP=${as#*:}; p=$SP-$k
        [ "$SP" = "$DN" ] && continue
        case " $seen " in *" $SP/$p "*) continue ;; esac      # two arms on one label (a test): one pair
        # shellcheck disable=SC2254
        [ -z "$ONLY" ] || case $cell:$a:s$s in $ONLY) ;; *) continue ;; esac
        miss=
        for x in "$DN/$d.json" "$DN/frames/$d.yuv" "$SP/$p.json" "$SP/frames/$p.yuv"; do [ -s "$OUT/$x" ] || miss="$miss $x"; done
        [ -z "$miss" ] || { log "skip $cell $a s$s: missing$miss"; continue; }
        hp=$(sha "$OUT/$SP/$p.json")
        if [ -f "$W/stamp/$d" ] && [ "$(cat "$W/stamp/$d")" != "$hd" ]; then rm -f "$b"-*; fi   # OFF again: all its pairs
        if [ -f "$W/stamp/$p" ] && [ "$(cat "$W/stamp/$p")" != "$hd $hp" ]; then rm -f "$b-$SP"-* "$b-$DN-left-$SP-right.mp4"; fi
        stale "$d" "$hd"; stale "$p" "$hd $hp"
        twin=
        if [ "$hp" = "$hd" ] && [ "$hp" != "none none" ]; then twin=$d
        else for x in $seen; do [ "$(sha "$OUT/$x.json")" = "$hp" ] && [ "$hp" != "none none" ] && { twin=${x#*/}; break; }; done; fi
        if [ -n "$twin" ]; then
            [ "$(cat "$W/same/$p.txt" 2>/dev/null)" = "$twin" ] || echo "$twin" > "$W/same/$p.txt"
            log "SAME bytes $cell $a s$s: $p is $twin (frames and audio sha256): not measured again"
            continue
        fi
        rm -f "$W/same/$p.txt"; seen="$seen $SP/$p"
        # frames and sound under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in fr/
        for x in "$DN/$d" "$SP/$p"; do
            ln -sf "$OUT/${x%/*}/frames/${x#*/}.yuv" "$W/fr/${x#*/}.yuv"; ln -sf "$OUT/${x%/*}/frames/${x#*/}.audio.npy" "$W/fr/${x#*/}.aud.npy"
        done
        so first "$W/first/$p.json" "$CPU" "$PY" -I "$D/qualtab1574.py" first "$OUT/$DN/$d" "$OUT/$SP/$p"
        # frame steps (the pan hitch; frame 0 against the start picture in the first-keyframe cell): OFF against itself,
        # the arm against OFF
        fo steps "$W/steps/$d.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$W/fr/$d.yuv" "$W/fr/$d.yuv" "$first" -
        fo steps "$W/steps/$p.json" "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows @TMP@ "$W/fr/$d.yuv" "$W/fr/$p.yuv" "$first" -
        raw "$d" && raw "$p" || continue
        cd=$W/clips/$d-raw.mp4; cp=$W/clips/$p-raw.mp4
        for n in "$d" "$p"; do
            c=$W/clips/$n-raw.mp4
            echo "$n|HyperFlow Flash ${n%%-*} $F|${F#f}|$c" > "$W/tmp/pulse.$n.list"
            fo pulse "$W/pulse/$n.jsonl" "$CPU" "$PY" -I "$PULSE" read @TMP@ "$W/tmp/pulse.$n.list"
            so cadence "$W/cadence/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/cadence.py" "$c"
            fo method "$W/method/$n-raw.json" "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" @TMP@ "$c"
            if [ $cell = text ]; then
                so bgkept "$W/bgkept/$n-raw.json" "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c"
            else
                so pf-fur "$W/pf-fur/$n-raw.txt" env BOX=$BOX MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c"
                so dark "$W/dark/$n-raw.txt" env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c"
            fi
        done
        echo "$p $cd $cp" > "$W/tmp/bg.$p.pairs"
        fo bg "$W/bg/$p.jsonl" "$CPU" "$PY" -I "$T/t990/bgstab.py" --pairs "$W/tmp/bg.$p.pairs" --out @TMP@ --viz "$W/bgviz"
        # for looking: OFF left, the arm right; each clip's own frame-step video (x8) under its colour video; arm minus OFF
        for n in "$d" "$p"; do
            fo diff "$W/look/$n-diff.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$W/clips/$n-raw.mp4" -vf "$DIFF" $X264 -an @TMP@
        done
        txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
        sbs=$b-$DN-left-$SP-right.mp4
        fo sbs "$sbs" "$CPU" ffmpeg -v error -y -threads 4 -i "$cd" -i "$cp" -filter_complex \
            "[0:v]drawtext=text='OFF $DN s$s':$txt[a];[1:v]drawtext=text='$a $SP s$s':$txt[b];[a][b]hstack=inputs=2" $X264 -an @TMP@
        [ -s "$W/look/$d-diff.mp4" ] && [ -s "$W/look/$p-diff.mp4" ] && [ -s "$sbs" ] && \
            fo page "$b-$SP-page.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$sbs" -i "$W/look/$d-diff.mp4" \
                -i "$W/look/$p-diff.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
        fo minus "$b-$SP-minus-OFF-x8.mp4" "$CPU" ffmpeg -v error -y -threads 4 -i "$cp" -i "$cd" -filter_complex \
            "[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,$X8" $X264 -an @TMP@
        if [ $cell = text ]; then
            for w in centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160; do
                fo crops "$b-$SP-${w%%:*}.png" "$CPU" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" "$TF" "OFF $DN=$cd" "$a $SP=$cp"
            done
        else
            for w in quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110; do
                fo crops "$b-$SP-${w%%:*}.png" "$CPU" "$PY" -I "$SC/crops.py" @TMP@ "${w#*:}" 8,24,120 \
                    "start picture=$FR/ex4-first.png" "OFF $DN=$cd" "$a $SP=$cp"
            done
        fi
        log "measured $cell $a s$s"
    done
    # the VBench list: every clip of this cell and seed that has its export and is no twin of another
    for as in "off:$DN" $ARMS; do
        n=${as#*:}-$k
        [ -s "$W/clips/$n-raw.mp4" ] && [ ! -f "$W/same/$n.txt" ] && ! grep -q " vb1574-$n " "$W/tmp/vb.list" \
            && echo "$W/clips/$n-raw.mp4 vb1574-$n $DIMS $VBD/$n.log" >> "$W/tmp/vb.list"
    done
done
done
mkdir -p "$VBD"; mv "$W/tmp/vb.list" "$VBL"
log "VBench list: $(grep -c . "$VBL" || true) clips in $VBL (for fasth3-score --list; not started here)"

"$CPU" "$PY" -I "$D/qualtab1574.py" table 2>> "$W/log/table.err" </dev/null && log "table: $OUTD/QUAL-1574.txt" || { log "FAILED table"; fail=1; }
log "qual done: fail=$fail"
exit $fail
