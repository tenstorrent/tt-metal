#!/bin/bash
# t1429 post step, CPU only, idempotent: run it again whenever more clips exist (from t1419/post1419.sh).
#   bash post1429.sh
# For every finished clip under /home/smarton/fasth3/data/t1429/out/<label>/ (lossless <name>.yuv + <name>.json):
#   1. the one export: raw x264 veryfast crf 17 mbtree=0 from the lossless frames, no filter (t1345/measure1345.py
#      export --arms raw) -> post/clips/<name>-raw.mp4; its diff video (frame minus previous, abs, x8) -> -diff.mp4;
#      colour over diff -> -page.mp4
#   2. RULE's measures (chat-run's scripts, read only, python -I): method.py, first.py, bgkept.py, cadence.py,
#      perframe.py on the fur window, dark.py
#   3. steps1429.py rows: RULE lines 4 and 5 and the first-pass numbers, each arm against arm S of its own job
#   4. 2x crop sheets (sharp-chili/crops.py, read only) of RULE's four windows at frames 8,24,60,120,180,235:
#      the S row, then one row per arm of the job -> post/crops/<label>-<mode>-s<seed>-<window>.jpg
#   5. the pulse read (t1432/pulse1432.py, read only) -> post/pulse.jsonl
# Results: /home/smarton/fasth3/data/t1429/post/. Every CPU step runs through fasth3-cpu. steps1429.py table reads them.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1429
R=$D/post
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg          # the start picture the chat-run scripts were run with
FR=$D/frames
M5=$T/t1345/measure1345.py
CROPS=/home/smarton/fasth3/private/sharp-chili/crops.py
PULSE=$T/worktrees/t1432/tt-project/t1432/pulse1432.py
BOX=100,330,320,240
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,log,crops,pf-fur,first,dark,bgkept,cadence,method,steps} "$D/tmp"
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post.log"; }

tool() {  # tool <folder> <env> <script in chat-run> <clip> [name]
    local o="$R/$1/${5:-$(basename "$4" .mp4)}.txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py|cadence.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {  # bg <clip> [name]
    local o="$R/bgkept/${2:-$(basename "$1" .mp4)}.json" r
    [ -s "$o" ] && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
method() {  # method <clip> [name]
    local n=${2:-$(basename "$1" .mp4)}
    [ -s "$R/method/$n.json" ] && return 0
    "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" "$R/method/$n.json.tmp" "$1" > "$R/method/$n.txt" 2>> "$R/log/method.err" </dev/null \
        && mv "$R/method/$n.json.tmp" "$R/method/$n.json" || { log "FAILED method $1"; rm -f "$R/method/$n.json.tmp"; }
}
measure() {  # measure <clip.mp4> [name]
    local c=$1 n=${2:-$(basename "$1" .mp4)}
    method "$c" "$n"
    tool first "T1419=1" first.py "$c" "$n"
    tool cadence "T1419=1" cadence.py "$c" "$n"
    bg "$c" "$n"
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c" "$n"
    tool dark "T1419=1" dark.py "$c" "$n"
}

# ---- per clip
: > "$D/tmp/pulse.list"
for y in "$D"/out/*/*.yuv; do
    [ -s "$y" ] || continue
    n=$(basename "$y" .yuv); j=${y%.yuv}.json
    [ -s "$j" ] || continue
    grep -q '"error": "' "$j" && continue
    case "$n" in *-r[0-9]*) continue ;; esac    # a timed repeat of a clip: its record's seconds are read, its frames are not
    c=$R/clips/$n-raw.mp4
    if [ ! -s "$c" ]; then
        "$CPU" "$PY" -I "$M5" export "$y" "$FR/ex4-first.png" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; continue; }
        log "exported $n"
    fi
    if [ ! -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$D/tmp/$n-diff.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$D/tmp/$n-diff.mp4" "$R/clips/$n-diff.mp4" || log "FAILED diff $n"
    fi
    if [ ! -s "$R/clips/$n-page.mp4" ] && [ -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -i "$R/clips/$n-diff.mp4" -filter_complex vstack=inputs=2 $X264 -an "$D/tmp/$n-page.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$D/tmp/$n-page.mp4" "$R/clips/$n-page.mp4" || log "FAILED page $n"
    fi
    cs=$(echo "$n" | sed -n 's/^[a-z0-9]*-\([a-z0-9]*\)s-n[0-9]*-.*/\1/p')    # the scene: ex4 (hedgehog) or mo (motion, text alone)
    if [ "$cs" = ex4 ]; then measure "$c"; else    # another scene: the tools that read the hedgehog's own windows are left out
        tool first "T1419=1" first.py "$c"; tool cadence "T1419=1" cadence.py "$c"; bg "$c"; tool dark "T1419=1" dark.py "$c"
    fi
    # RULE lines 4 and 5 and the first pass: against arm S of the same job (the clip itself when it is S)
    arm=$(echo "$n" | sed -n 's/.*-n[0-9]*-\([A-Z][0-9]*\)-[aet]-s[0-9]*\(-r[0-9]*\)\?$/\1/p')
    s=$(dirname "$y")/$(echo "$n" | sed 's/-n\([0-9]*\)-[A-Z][0-9]*-\([aet]\)-s\([0-9]*\).*$/-n\1-S-\2-s\3/').yuv
    if [ ! -s "$R/steps/$n.json" ] && [ -s "$s" ]; then
        last=-; case "$n" in *-e-s*) last=$FR/$cs-last.png ;; esac    # the scene's own pictures (frames/ex4-*.png, frames/mo-*.png)
        first=$FR/$cs-first.png; case "$n" in *-t-s*) first=- ;; esac
        "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows "$D/tmp/$n.steps.json" "$s" "$y" "$first" "$last" >> "$R/log/steps.log" 2>&1 </dev/null \
            && mv "$D/tmp/$n.steps.json" "$R/steps/$n.json" || log "FAILED steps $n"
    fi
    [ "$cs" = ex4 ] && echo "$n|HyperFlow arm ${arm:-?}|$(grep -o '"forwards": [0-9]*' "$j" | head -1 | tr -dc 0-9)|$c" >> "$D/tmp/pulse.list"
done

# ---- per job, mode and seed: 2x crops of RULE's windows, S row first, then every arm of the job
for d in "$D"/out/*/; do
    l=$(basename "$d")
    for sc in "$R"/clips/$l-*s-n[0-9]*-S-[aet]-s[0-9][0-9]-raw.mp4; do
        [ -s "$sc" ] || continue
        k=$(basename "$sc" -raw.mp4); ms=${k#*-S-}     # e-s44
        cs=${k#$l-}; nf=${cs#*s-n}; nf=${nf%%-*}; cs=${cs%%s-n[0-9]*}    # ex4 or mo; the clip's frames (243, 124)
        key=$l-$ms; at=8,24,60,120,180,235
        [ "$nf" = 243 ] || { key=$l-n$nf-$ms; at=8,24,48,72,96,118; }    # a shorter clip: a sheet of its own, frames inside it
        # a job with both scenes in one mode: the tracking shot's sheets and arms list get the scene in their name
        [ "$cs" = ex4 ] || [ ! -s "$R/clips/$l-ex4s-n$nf-S-$ms-raw.mp4" ] || key=$key-$cs
        A="S=$sc"
        for c in "$R"/clips/$l-${cs}s-n$nf-*-$ms-raw.mp4; do
            a=$(basename "$c" -raw.mp4); a=${a#$l-${cs}s-n$nf-}; a=${a%-$ms}
            [ "$a" = S ] || A="$A|$a=$c"
        done
        [ "$(cat "$R/crops/$key.arms" 2>/dev/null)" = "$A" ] && continue
        ok=1
        W="quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110 sign:1150,300,192,192"
        # the motion scene has no start picture to choose windows on: four fixed windows (centre, left, right, ground)
        [ "$cs" = ex4 ] || W="centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160"
        for w in $W; do
            ( IFS='|'; set -- $A; "$CPU" "$PY" -I "$CROPS" "$R/crops/$key-${w%%:*}.jpg" "${w#*:}" $at "$@" >> "$R/log/crops.log" 2>&1 </dev/null ) || { ok=0; log "FAILED crops $key ${w%%:*}"; }
        done
        [ $ok = 1 ] && echo "$A" > "$R/crops/$key.arms"
    done
done

# ---- the pulse read (17-frame period on still pixels); rows already read are skipped by the tool
"$CPU" "$PY" -I "$PULSE" read "$R/pulse.jsonl" "$D/tmp/pulse.list" >> "$R/log/pulse.log" 2>&1 </dev/null || log "FAILED pulse"
"$PY" -I "$T/t1429/steps1429.py" table > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || log "FAILED table"
log "post done"
