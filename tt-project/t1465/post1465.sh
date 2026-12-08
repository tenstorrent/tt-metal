#!/bin/bash
# Task #1465 post step (CPU only, no device), from tt-project/t1445/post1445.sh with the paths of this task:
# for every finished clip of the given job labels the raw export (one export line for every clip), the difference
# video, the colour-over-difference page, the measures of the model accuracy method, the frame steps and audio rows;
# then the hitch read, the crop sheets, the thin-line rows and the swim rows, and the tables.
#   post1465.sh <label> [<label> ...]        e.g. post1465.sh hffm4            (served 8-step HyperFlow tracking shots)
#                                                 post1465.sh flashs41 flashs42 (the ltx-rt port, arm S)
# Labels hffm*: task 1429's served driver (frames at out/<label>/<name>.yuv, sound <name>.aud.npy).
# Labels flashs*: task 1445's port driver (frames at out/<label>/frames/<name>.yuv, sound <name>.audio.npy).
# Beside this task's clips stand task 1445's (the port at 6 forwards, the author's branch at 4 and 6) and task 1429's
# served clips of the stream request: read only. Every step is skipped when its output is there, so a rerun goes on.
# Nothing is written outside /home/smarton/fasth3/data/t1465 (but the .aud.npy link beside this task's own frames).
set -o pipefail
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg          # the start picture the chat-run scripts were run with
M5=$T/t1345/measure1345.py
SC=/home/smarton/fasth3/private/sharp-chili
PULSE=$T/t1438/pulse1432.py    # the same file as task 1432's (sha256 9e990c3c7ff9); its worktree was swept
D=/home/smarton/fasth3/data/t1465; R=$D/post
P5=/home/smarton/fasth3/data/t1445/post; FR=/home/smarton/fasth3/data/t1445/frames   # task 1445's clips and pictures
SV=/home/smarton/fasth3/data/t1429                                                    # task 1429's served clips
SL=${T1465_SERVED_LABEL:-hffm4}        # the job label of this task's served tracking shots
BOX=100,330,320,240
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
[ $# -ge 1 ] || { echo "usage: post1465.sh <label> [<label> ...]"; exit 2; }
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p $R/{clips,log,crops,pf-fur,first,dark,bgkept,cadence,method,steps,tmp,bgviz,hitch} || exit 3
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post.log"; }

tool() {  # tool <folder> <env> <script in chat-run> <clip>
    local o="$R/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py|cadence.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {  # bg <clip>
    local o="$R/bgkept/$(basename "$1" .mp4).json" r
    [ -s "$o" ] && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$1" </dev/null 2>> "$R/log/bgkept.err" | tail -1)
    case "$r" in \{*) echo "$r" > "$o" ;; *) log "FAILED bgkept $1" ;; esac
}
method() {  # method <clip>
    local n; n=$(basename "$1" .mp4)
    [ -s "$R/method/$n.json" ] && return 0
    "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" "$R/method/$n.json.tmp" "$1" > "$R/method/$n.txt" 2>> "$R/log/method.err" </dev/null \
        && mv "$R/method/$n.json.tmp" "$R/method/$n.json" || { log "FAILED method $1"; rm -f "$R/method/$n.json.tmp"; }
}
served() {  # served <clip name>: the served 8-step HyperFlow clip of the same request and seed, "<yuv> <raw mp4>"
    local s=${1##*-s} n
    case $1 in
        *-ex4s-n243-f?-e-s44) n=hffe5/hffe5-ex4s-n243-S-e-s44 ;;
        *-ex4s-n243-f?-e-s4[23]) n=hffs1/hffs1-ex4s-n243-S-e-s$s ;;
        *-ex4s-n243-f?-a-s44) n=hffs1/hffs1-ex4s-n243-S-a-s44 ;;
        # the tracking shot: this task's own served clips (seeds 44, 42, 43)
        *-mos-n243-*-t-s4[234]) echo "$D/out/$SL/$SL-mos-n243-S-t-s$s.yuv $R/clips/$SL-mos-n243-S-t-s$s-raw.mp4"; return 0 ;;
        *) return 1 ;;
    esac
    echo "$SV/out/$n.yuv $SV/post/clips/$(basename $n)-raw.mp4"
}
sheet() {  # sheet <name> <x,y,w,h> <frames> NAME=clip ...
    local o=$R/crops/$1.jpg
    [ -s "$o" ] && return 0
    "$CPU" "$PY" -I "$SC/crops.py" "$R/tmp/$1.jpg" "$2" "$3" "${@:4}" >> "$R/log/crops.log" 2>&1 </dev/null && mv "$R/tmp/$1.jpg" "$o" && return 0
    log "FAILED crops $1"; return 1
}

log "post start: $*"
for label in "$@"; do
    O=$D/out/$label
    case $label in hffm*) F=$O; pat='hffm*-mos-*.json' ;; *) F=$O/frames; pat='flash?-*.json' ;; esac
    for rec in "$O"/$pat; do
        [ -s "$rec" ] || continue
        n=$(basename "$rec" .json)
        case $n in flash?-w*|*-r[0-9]) continue ;; esac     # a warm-up clip is no row; a repeat is read for its seconds only
        y=$F/$n.yuv; c=$R/clips/$n-raw.mp4; d=$R/clips/$n-diff.mp4; p=$R/clips/$n-page.mp4
        if [ ! -s "$c" ]; then
            [ -s "$y" ] || { log "no frames for $n"; continue; }
            "$CPU" "$PY" -I "$M5" export "$y" "$FR/ex4-first.png" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; continue; }
            [ -s "$c" ] || { log "FAILED export $n: no $c"; continue; }
            log "exported $n"
        fi
        [ -s "$d" ] || { "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$R/tmp/$n-diff.mp4" </dev/null 2>> "$R/log/ffmpeg.err" && mv "$R/tmp/$n-diff.mp4" "$d" || log "FAILED diff $n"; }
        [ -s "$p" ] || { "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -i "$d" -filter_complex vstack=inputs=2 $X264 -an "$R/tmp/$n-page.mp4" </dev/null 2>> "$R/log/ffmpeg.err" && mv "$R/tmp/$n-page.mp4" "$p" || log "FAILED page $n"; }
        case $n in
            *-ex4s-n243-*) method "$c"; tool first "T1419=1" first.py "$c"; tool cadence "T1419=1" cadence.py "$c"; bg "$c"
                tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"; tool dark "T1419=1" dark.py "$c" ;;
            *) tool first "T1419=1" first.py "$c"; tool cadence "T1419=1" cadence.py "$c"; bg "$c"; tool dark "T1419=1" dark.py "$c" ;;
        esac
        s=$R/steps/$n.json
        if [ ! -s "$s" ] && [ -s "$y" ]; then
            # steps1429.py reads the sound from <name>.aud.npy beside the frames; the port driver writes <name>.audio.npy
            [ -e "$F/$n.aud.npy" ] || ln -s "$n.audio.npy" "$F/$n.aud.npy"
            sy=$y; sv=
            case $n in hffm*) ;; *) sv=$(served "$n") && sy=${sv%% *} ;; esac     # a served clip is read against itself
            ty=
            if [ ! -s "$sy" ]; then
                # task 1429's lossless frames are deleted: its crf-17 export decoded back into tmp, its sound record
                # linked beside it; the rows of such a clip are marked (steps/<name>.served-from-export)
                sm=${sv##* }; ty=$R/tmp/$(basename "$sy")
                "$CPU" ffmpeg -v error -y -threads 4 -i "$sm" -pix_fmt yuv420p -f rawvideo "$ty" </dev/null 2>> "$R/log/ffmpeg.err" \
                    && ln -sf "${sy%.yuv}.aud.npy" "${ty%.yuv}.aud.npy" && sy=$ty || log "FAILED served frames of $n from $sm"
            fi
            first=$FR/ex4-first.png; last=-
            case $n in *-t-s*) first=- ;; *-e-s*) last=$FR/ex4-last.png ;; esac
            "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows "$R/tmp/$n.steps.json" "$sy" "$y" "$first" "$last" >> "$R/log/steps.log" 2>&1 </dev/null \
                && mv "$R/tmp/$n.steps.json" "$s" || log "FAILED steps $n"
            [ -z "$ty" ] || { [ ! -s "$s" ] || : > "$R/steps/$n.served-from-export"; rm -f "$ty" "${ty%.yuv}.aud.npy"; }
        fi
        log "measured $n"
    done
    # the hitch read of this label's tracking shots (look3.py, top.py, one sheet per clip at frames 28, 52, 76)
    ys=()
    for y in "$F"/*-mos-n243-*-t-s4[234].yuv; do [ -s "$y" ] && ys+=("$y"); done
    if [ ${#ys[@]} -gt 0 ] && [ ! -s "$R/HITCH-$label.txt" ]; then
        bash "$T/t1445/hitch1445.sh" "$R/HITCH-$label.txt" "$R/hitch" "${ys[@]}" >> "$R/log/hitch.log" 2>&1 </dev/null || log "FAILED hitch $label"
    fi
done

# pulse of the still pixels (the hedgehog clips at 10 s), only the clips not read yet
: > $R/tmp/pulse.list
for c in $R/clips/flash?-ex4s-n243-*-raw.mp4; do
    [ -s "$c" ] || continue
    n=$(basename "$c" -raw.mp4); f=${n#*-f}; f=${f%%-*}
    grep -qs "\"name\": \"$n\"" $R/pulse.jsonl || echo "$n|HyperFlow Flash ${n%%-*} f$f|$f|$c" >> $R/tmp/pulse.list
done
if [ -s $R/tmp/pulse.list ]; then
    "$CPU" "$PY" -I "$PULSE" read "$R/tmp/pulse.new.jsonl" "$R/tmp/pulse.list" >> "$R/log/pulse.log" 2>&1 </dev/null \
        && cat "$R/tmp/pulse.new.jsonl" >> "$R/pulse.jsonl" || log "FAILED pulse"
    rm -f "$R/tmp/pulse.new.jsonl"
fi

# sheets, thin lines and swim, per request and seed: served | this task's port clips (S4, S6 on the final head) |
# task 1445's clips of the same seed (S6 the port, A4 and A6 the author's branch) | TT Console on the stream request
for k in ex4s-n243:e-s44 ex4s-n243:e-s42 ex4s-n243:e-s43 mos-n243:t-s44 mos-n243:t-s42 mos-n243:t-s43; do
    pre=${k%%:*}; post=${k#*:}; key=$pre-$post; seed=${post##*-s}
    arms=(); darms=(); tag=; mine=0
    for f in 4 6; do
        c=$R/clips/flashS-$pre-f$f-$post-raw.mp4
        [ -s "$c" ] && { arms+=("S${f}h=$c"); darms+=("S${f}h=${c%-raw.mp4}-diff.mp4"); tag=${tag}S${f}h; mine=1; }
    done
    for a in S:6 A:6 A:4; do
        c=$P5/clips/flash${a%%:*}-$pre-f${a#*:}-$post-raw.mp4
        [ -s "$c" ] && { arms+=("${a%%:*}${a#*:}=$c"); darms+=("${a%%:*}${a#*:}=${c%-raw.mp4}-diff.mp4"); tag=$tag${a%%:*}${a#*:}; }
    done
    S=; sv=$(served "flashS-$pre-f6-$post") && S=${sv##* }
    [ -s "$S" ] || continue
    # the stream request is read only once this task has a port clip there; the tracking shot once served is there
    case $pre in ex4s-*) [ $mine = 1 ] || continue ;; esac
    [ -n "$tag" ] || continue
    rows=("served=$S" "${arms[@]}"); drows=("served=${S%-raw.mp4}-diff.mp4" "${darms[@]}")
    case $pre in
        ex4s-*)
            for w in quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110; do
                sheet "$key-${w%%:*}-$tag-ttc" "${w#*:}" 8,24,120 "${rows[@]}" "TTC=$CHAT/cb/b4/ttc-s$seed.mp4" \
                    || sheet "$key-${w%%:*}-$tag" "${w#*:}" 8,24,120 "${rows[@]}"
            done
            sheet "$key-head0to8-$tag" $BOX 0,1,2,3,4,5,6,7,8 "${rows[@]}"
            for w in sign:1150,300,192,192 leaves:0,270,192,192; do sheet "$key-diff-${w%%:*}-$tag" "${w#*:}" 8,24,60,120,180,235 "${drows[@]}"; done
            if [ ! -s "$R/CRISP-$key-$tag.txt" ]; then
                rm -f "$R/tmp/crisp-$key.jsonl"
                "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" "$R/tmp/crisp-$key.jsonl" "S=$S" "${arms[@]}" >> "$R/log/crisp.log" 2>&1 </dev/null \
                    && python3 $T/t1429/crisprows.py "$R/tmp/crisp-$key.jsonl" > "$R/CRISP-$key-$tag.txt" || log "FAILED crisp $key"
            fi ;;
        mos-*)
            for w in centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160; do
                sheet "$key-${w%%:*}-$tag" "${w#*:}" 8,24,60,120,180,235 "${rows[@]}"
                sheet "$key-diff-${w%%:*}-$tag" "${w#*:}" 28,52,76,124,196 "${drows[@]}"
            done ;;
    esac
    if [ ! -s "$R/BG-$key-$tag.txt" ]; then
        : > "$R/tmp/bg-$key.pairs"; rm -f "$R/tmp/bg-$key.jsonl"
        for a in "${arms[@]}"; do echo "$key:${a%%=*} $S ${a#*=}" >> "$R/tmp/bg-$key.pairs"; done
        "$CPU" "$PY" $T/t990/bgstab.py --pairs "$R/tmp/bg-$key.pairs" --out "$R/tmp/bg-$key.jsonl" --viz $R/bgviz > /dev/null 2>> "$R/log/bg.err" </dev/null \
            && python3 $T/t1429/bgrows.py "$R/tmp/bg-$key.jsonl" > "$R/BG-$key-$tag.txt" || log "FAILED bg $key"
    fi
    log "sheets $key $tag"
done
python3 -I $T/t1465/pan1465.py "$R" "$SL" > "$R/PAN.tmp" 2>> "$R/log/rows.err" && mv "$R/PAN.tmp" "$R/PAN.txt" || log "FAILED pan table"
if ls $R/clips/flash?-*-raw.mp4 > /dev/null 2>&1; then
    python3 -I $T/t1445/rows1445.py "$R" > "$R/ROWS.tmp" 2>> "$R/log/rows.err" && mv "$R/ROWS.tmp" "$R/ROWS.txt" || log "FAILED rows"
fi
log "post done: $* ($(ls $R/clips/*-raw.mp4 2>/dev/null | wc -l) clips, $(grep -c FAILED "$R/log/post.log") failed steps in the log)"
