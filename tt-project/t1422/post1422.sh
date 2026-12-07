#!/bin/bash
# t1422 post step, CPU only, idempotent: run it again whenever more clips exist.
#   bash post1422.sh
# For every finished clip in /home/smarton/fasth3/data/t1422/out/<label>/ (lossless <name>.yuv + <name>.json):
#   1. the one export: raw x264 veryfast crf 17 mbtree=0 from the lossless frames, no sharpen, no serving filter
#      (t1345/measure1345.py export --arms raw) -> clips/<name>-raw.mp4
#   2. the frame-difference video of that mp4 (frame minus previous, abs per colour channel, x8; the relayer's
#      filter) -> clips/<name>-diff.mp4, and the page clip with its sound at -15 dB -> clips/<name>-page.mp4
#   3. the measures of RULE.txt: perframe.py (fur window), first.py, dark.py, bgkept.py, cadence.py, method.py
#      (chat-run's scripts, read only), t1334 rows (head, last frame), t1380 headdrop, extra1422.py (seams, joins,
#      pulse, colour, banding, grain crawl, audio)
#   4. per seed: 2x crop sheets at 8/24/120, same-noise pairs (PSNR, PCC, audio cosine), side-by-side videos
#   5. cross-check: a serving-like export of the F and S clips (clips/<name>-srvx.mp4) measured with method.py beside
#      the relayer's front-door clips in /home/smarton/chat-run/cb/b4 (read only)
# Results: /home/smarton/fasth3/private/fast-vs-full/. Every CPU step runs through fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
D=${T1422_D:-/home/smarton/fasth3/data/t1422}          # T1422_D, T1422_R: a scratch copy for a test of this script
R=${T1422_R:-/home/smarton/fasth3/private/fast-vs-full}
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg          # the start picture the chat-run scripts were run with
FR=$D/frames
M5=$T/t1345/measure1345.py
M4=$T/t1334/measure1334.py
PX=$T/t1361/pairs1361.py
HD=$T/t1380/headdrop1380.py
X=$T/t1422/extra1422.py
BOX=100,330,320,240
FACE=270,100,240,220
HANDS=340,480,220,140
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$R"/{clips,log,crops,pairs,pf-fur,first,dark,bgkept,cadence,method,pf-face} "$D/tmp"
exec 9>> "$R/log/post.lock"; flock 9    # one post run at a time: postwatch1422.sh and ladwatch1422.sh may both call this
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post.log"; }

tool() {  # tool <folder> <env> <script in chat-run> <clip> [name]
    local o="$R/$1/${5:-$(basename "$4" .mp4)}.txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py|cadence.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
bg() {
    local o="$R/bgkept/$(basename "$1" .mp4).json" r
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
have() { [ -s "$R/clips/$1-raw.mp4" ]; }

# ---- per clip
NAMES=
for j in "$D"/out/*/*.json; do
    [ -s "$j" ] || continue
    n=$(basename "$j" .json); y=${j%.json}.yuv
    [ -s "$y" ] || continue
    grep -q '"error"' "$j" && continue
    case "$n" in *-ex4fl-10-*) first=$FR/ex4-first.png; last=$FR/ex4-last.png; kind=ex4fl ;;
                 *-ex4s-4-*)   first=$FR/ex4-first.png; last=-;                kind=ex4s ;;
                 *-ex6fl-10-*) first=$FR/ex6-first.png; last=$FR/ex6-last.png; kind=ex6fl ;;
                 *) continue ;; esac
    c=$R/clips/$n-raw.mp4
    if [ ! -s "$c" ]; then
        "$CPU" "$PY" -I "$M5" export "$y" "$first" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; continue; }
        log "exported $n"
    fi
    if [ ! -s "$R/clips/$n-diff.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$D/tmp/$n-diff.mp4" </dev/null 2>> "$R/log/diff.err" \
            && mv "$D/tmp/$n-diff.mp4" "$R/clips/$n-diff.mp4" || log "FAILED diff $n"
    fi
    rate=$(grep -o '"sampling_rate": [0-9]*' "$j" | grep -o '[0-9]*$')
    if [ ! -s "$R/clips/$n-page.mp4" ] && [ -s "${j%.json}.aud.npy" ] && [ -n "$rate" ]; then
        "$CPU" "$PY" -I "$X" wav "${j%.json}.aud.npy" "$rate" "$D/tmp/$n.wav" </dev/null 2>> "$R/log/page.err" \
            && "$CPU" ffmpeg -v error -y -i "$c" -i "$D/tmp/$n.wav" -c:v copy -af volume=-15dB -c:a aac -b:a 192k -shortest "$D/tmp/$n-page.mp4" </dev/null 2>> "$R/log/page.err" \
            && mv "$D/tmp/$n-page.mp4" "$R/clips/$n-page.mp4" || log "FAILED page $n"
        rm -f "$D/tmp/$n.wav"
    fi
    "$CPU" "$PY" -I "$X" extra "$R/extra.jsonl" "$n" "$y" "$first" "$last" "${j%.json}.aud.npy" "${rate:-0}" >> "$R/log/extra.log" 2>&1 </dev/null || log "FAILED extra $n"
    case "$kind" in
    ex4fl)
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
        tool first "T1422=1" first.py "$c"
        tool dark "T1422=1" dark.py "$c"
        tool cadence "T1422=1" cadence.py "$c"
        bg "$c"
        method "$c"
        grep -qs "\"$n-raw" "$R/rows.jsonl" || "$CPU" "$PY" -I "$M4" rows "$R" "$first" "$last" "$c" >> "$R/log/rows.log" 2>&1 </dev/null || log "FAILED rows $n"
        NAMES="$NAMES $n" ;;
    ex4s)   # 4 s start-picture clip (msg 3556): perframe's figures at frames 8 / 24 / 96
        o=$R/pf-fur/$n-raw.txt
        [ -s "$o" ] || { env BOX=$BOX MARGIN=16 FRAMES=0,1,2,3,4,5,6,8,10,12,16,24,48,96 "$CPU" "$PY" -I "$M5" rows "$PIC" "$c" > "$o.tmp" 2>> "$R/log/pf-fur.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED pf-fur $n"; }
        tool first "T1422=1" first.py "$c"
        bg "$c" ;;
    ex6fl)  # the face scene: face and hands windows against its own start picture, background by bgstab pairs below
        for w in face:$FACE hands:$HANDS; do
            o=$R/pf-face/$n-${w%%:*}.txt
            [ -s "$o" ] || { env BOX=${w#*:} MARGIN=16 "$CPU" "$PY" -I "$M5" rows "$first" "$c" > "$o.tmp" 2>> "$R/log/pf-face.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED pf-face $n"; }
        done
        bg "$c" ;;
    esac
done

# ---- head shift in frames 1-8 (t1380's measure), all 10 s hedgehog clips at once when the set grew
HEADS=; for n in $NAMES; do HEADS="$HEADS $n=$R/clips/$n-raw.mp4,$D/out/${n%%-*}/$n.yuv"; done
if [ -n "$HEADS" ] && [ "$(cat "$R/headdrop.names" 2>/dev/null)" != "$NAMES" ]; then
    "$CPU" "$PY" -I "$HD" rows "$R/headdrop.json" $HEADS >> "$R/log/headdrop.log" 2>&1 </dev/null && echo "$NAMES" > "$R/headdrop.names" || log "FAILED headdrop"
fi

# ---- per seed: crops, pairs, side-by-side, serving-like export for the cross-check
pair() {  # pair <label> <base name> <arm name>
    have "$2" && have "$3" || return 0
    "$CPU" "$PY" -I "$PX" stats "$R" "$1" "$R/clips/$2-raw.mp4" "$R/clips/$3-raw.mp4" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED pair $1"
    local a=$D/out/${2%%-*}/$2.aud.npy b=$D/out/${3%%-*}/$3.aud.npy
    [ -s "$a" ] && [ -s "$b" ] && { "$CPU" "$PY" -I "$X" audcos "$R/audcos.jsonl" "$1" "$a" "$b" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED audcos $1"; }
}
side() {  # side <out name> <left title> <left name> <right title> <right name>
    have "$3" && have "$5" || return 0
    [ -s "$R/pairs/$1.mp4" ] && return 0
    "$CPU" "$PY" -I "$PX" video "$R/pairs/$1.mp4" "$2" "$R/clips/$3-raw.mp4" "$4" "$R/clips/$5-raw.mp4" >> "$R/log/pairs.log" 2>&1 </dev/null || log "FAILED side $1"
}
for s in 44 42 43; do
    S=srv-ex4fl-10-f4-eu-s$s; F=srv-ex4fl-10-f3r1-2e-s$s; V=srv-ex4fl-10-f5-eu-s$s; L=v1n-ex4fl-10-f49-eu-s$s; O=off-ex4fl-10-f4-eu-s$s
    pair "F-vs-5 s$s" "$V" "$F"; pair "S-vs-5 s$s" "$V" "$S"; pair "F-vs-S s$s" "$S" "$F"
    pair "F-vs-50 s$s" "$L" "$F"; pair "S-vs-50 s$s" "$L" "$S"; pair "5-vs-50 s$s" "$L" "$V"; pair "O-vs-S s$s" "$S" "$O"
    for b in ba bf bs bv; do pair "$b-vs-S s$s" "$S" "$b-ex4fl-10-f4-eu-s$s"; done
    side "F-5-s$s" "5 full-size steps" "$V" "fast 3+1" "$F"
    side "F-50-s$s" "50 steps (v1n)" "$L" "fast 3+1" "$F"
    side "F-S-s$s" "one pass 4 as served" "$S" "fast 3+1" "$F"
    # 2x crops of the fur window at 8/24/120, every arm that exists; redone when an arm was added
    A=; for p in "one pass 4=$S" "fast 3+1=$F" "5 steps=$V" "50 steps v1n=$L" "all off=$O"; do have "${p#*=}" && A="$A|${p%%=*}=$R/clips/${p#*=}-raw.mp4"; done
    if [ -n "$A" ] && [ "$(cat "$R/crops/s$s.arms" 2>/dev/null)" != "$A" ]; then
        ( IFS='|'; set -- ${A#|}; env CROP_FRAMES=8,24,120 BOX=$BOX ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex4-first.png" "$R/crops/fur-s$s.jpg" "$@" >> "$R/log/crops.log" 2>&1 </dev/null \
            && env CROP_FRAMES=24,120,200 BOX=1150,300,192,192 ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex4-first.png" "$R/crops/sign-s$s.jpg" "$@" >> "$R/log/crops.log" 2>&1 </dev/null ) \
            && echo "$A" > "$R/crops/s$s.arms" || log "FAILED crops s$s"
    fi
    # cross-check with the relayer's front-door clips: serving-like export of F and S, method.py on both sides
    for n in "$S" "$F"; do
        have "$n" || continue
        [ -s "$R/clips/$n-srvx.mp4" ] || "$CPU" "$PY" -I "$X" served "$D/out/srv/$n.yuv" "$FR/ex4-first.png" "$R/clips/$n-srvx.mp4" >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED served $n"; continue; }
        method "$R/clips/$n-srvx.mp4"
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$R/clips/$n-srvx.mp4"
        tool first "T1422=1" first.py "$R/clips/$n-srvx.mp4"
    done
    for k in sf so; do
        [ -s "$CHAT/cb/b4/$k-s$s.mp4" ] || continue
        method "$CHAT/cb/b4/$k-s$s.mp4" "cb-b4-$k-s$s"
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$CHAT/cb/b4/$k-s$s.mp4" "cb-b4-$k-s$s"
        tool first "T1422=1" first.py "$CHAT/cb/b4/$k-s$s.mp4" "cb-b4-$k-s$s"
    done
done
# the face scene: crops and same-noise pairs
E=; for p in "one pass 4=srv-ex6fl-10-f4-eu-s44" "fast 3+1=srv-ex6fl-10-f3r1-2e-s44" "5 steps=srv-ex6fl-10-f5-eu-s44" "50 steps v1n=v1n-ex6fl-10-f49-eu-s44"; do
    have "${p#*=}" && E="$E|${p%%=*}=$R/clips/${p#*=}-raw.mp4"; done
if [ -n "$E" ] && [ "$(cat "$R/crops/ex6.arms" 2>/dev/null)" != "$E" ]; then
    ( IFS='|'; set -- ${E#|}; env CROP_FRAMES=8,24,120 BOX=$FACE ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex6-first.png" "$R/crops/face-ex6.jpg" "$@" >> "$R/log/crops.log" 2>&1 </dev/null \
        && env CROP_FRAMES=8,24,120 BOX=$HANDS ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex6-first.png" "$R/crops/hands-ex6.jpg" "$@" >> "$R/log/crops.log" 2>&1 </dev/null ) \
        && echo "$E" > "$R/crops/ex6.arms" || log "FAILED crops ex6"
fi
pair "ex6 F-vs-5 s44" srv-ex6fl-10-f5-eu-s44 srv-ex6fl-10-f3r1-2e-s44
pair "ex6 F-vs-50 s44" v1n-ex6fl-10-f49-eu-s44 srv-ex6fl-10-f3r1-2e-s44
pair "ex6 S-vs-5 s44" srv-ex6fl-10-f5-eu-s44 srv-ex6fl-10-f4-eu-s44
# background stability on the orbiting-camera scene (t990's rule: the arm against the dense full-size steps)
if have srv-ex6fl-10-f5-eu-s44 && [ ! -s "$R/bgstab.jsonl" ]; then
    : > "$D/tmp/bgstab.pairs"
    for p in "F-vs-5=srv-ex6fl-10-f3r1-2e-s44" "S-vs-5=srv-ex6fl-10-f4-eu-s44"; do
        have "${p#*=}" && echo "${p%%=*} $R/clips/srv-ex6fl-10-f5-eu-s44-raw.mp4 $R/clips/${p#*=}-raw.mp4" >> "$D/tmp/bgstab.pairs"; done
    [ -s "$D/tmp/bgstab.pairs" ] && { ( cd /home/smarton/fasth3/tt-metal && "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$D/tmp/bgstab.pairs" --out "$R/bgstab.jsonl" --viz "$R/crops/bgstab" ) >> "$R/log/bgstab.log" 2>&1 </dev/null || log "FAILED bgstab"; }
fi
"$CPU" "$PY" -I "$T/t1422/table1422.py" > "$R/log/table.log" 2>&1 </dev/null || log "FAILED table"
log "post done: $(ls "$R/clips" | grep -c -- '-raw.mp4$') raw clips"
