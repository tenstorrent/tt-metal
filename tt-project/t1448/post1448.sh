#!/bin/bash
# post1448.sh <chain name>: the CPU-only read step for task 1448's clips. Idempotent: a rerun skips what exists.
# For every finished clip $OUT/$PAT.json (+ .yuv): raw export (x264 veryfast crf 17 mbtree=0, measure1345 export
# --arms raw), a diff video, the perframe rows of each window in WINS, on the hedgehog also first.py (sign/leaves
# flicker) and bgkept.py; then the eye-window series + dip1448.py, grain1448.py (grain and saturation against S),
# crop sheets (eyes at CROPF, each window at 8/24/120), and table1448.py -> $R/ROWS.txt. Nothing is printed but
# one line per step in $R/log/post.log; look at the crops before a number is quoted (rule file).
# Defaults are the hedgehog clips of chain 'split' (job 634). The face scene sets:
#   PAT='srv-face-10-*' R=.../headturn/face FIRST=<start.png> PIC=<start picture> WINS='cheek=x,y,w,h mouth=x,y,w,h'
#   EYES=x,y,w,h HEDGE=0 FLABEL=F GB=<its own grain folder> REF=-   (S and F are among its own clips)
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
name=${1:?chain name}
D=tt-project/t1448
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
M5=tt-project/t1345/measure1345.py
FV=/home/smarton/fasth3/private/fast-vs-full
OUT=${OUT:-/home/smarton/fasth3/data/t1448/out/srv}
R=${R:-$FV/headturn/j1}
PAT=${PAT:-srv-ex4fl-10-*}
FIRST=${FIRST:-/home/smarton/fasth3/data/t1422/frames/ex4-first.png}
PIC=${PIC:-$CHAT/chili/ex4-first.jpg}
WINS=${WINS:-fur=100,330,320,240}
EYES=${EYES:-310,395,140,70}
CROPF=${CROPF:-48,52,56,60,64}
HEDGE=${HEDGE:-1}
EZOOM=${EZOOM:-2}                    # eye crops: 2x on the hedgehog, 3x on the face scene
FLABEL=${FLABEL:-Fc}                 # label of a 3+1 clip among the new ones (Fc: the control beside 1422's F)
GB=${GB:-$FV/headturn/b}             # grain1448.py's folder (S and F of 1422 are cached there)
REF=${REF:-$FV}                      # where S's and F's rows of the same request already are ('-': none)
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p "$R"/{clips,diff,first,bgkept,crops,log}
log() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') $*" >> "$R/log/post.log"; }
arm_of() {  # clip name -> arm label
    case "$1" in
        *-f4-eu-s*) echo S ;; *-f3r1-2e-s*) echo "$FLABEL" ;; *-f3r2-2e-s*) echo A ;; *-f4r1-2e-s*) echo B ;;
        *-f3r1-al-s*) echo L ;; *-f2r2-2e-s*) echo X ;; *-f3-eu-s*) echo R ;; *-f1r2-2e-s*) echo Y ;; *) echo Q ;;
    esac
}
seed_of() { echo "$1" | sed -E 's/.*-s([0-9]+)(-c[0-9])?$/\1/'; }
log "post $name start: $(ls "$OUT"/$PAT.json 2>/dev/null | wc -l) clips with a record"

series=() grain=() arms=""
for j in "$OUT"/$PAT.json; do
    [ -s "$j" ] || continue
    n=$(basename "$j" .json); y=${j%.json}.yuv; c=$R/clips/$n-raw.mp4
    case "$n" in *-c[1-4]) continue ;; esac          # chained clips have their own read
    a=$(arm_of "$n"); s=$(seed_of "$n")
    if [ ! -s "$c" ]; then
        [ -s "$y" ] || { log "no frames for $n"; continue; }
        "$CPU" "$PY" -I "$M5" export "$y" "$FIRST" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
            || { log "FAILED export $n"; continue; }
    fi
    [ -s "$c" ] || { log "no export for $n"; continue; }
    [ -s "$R/diff/$n-diff.mp4" ] || "$CPU" ffmpeg -v error -y -threads 4 -i "$c" -vf "$DIFF" $X264 -an "$R/diff/$n-diff.mp4" \
        </dev/null 2>> "$R/log/err.log" || log "FAILED diff $n"
    for w in $WINS; do
        wn=${w%%=*}; o=$R/pf-$wn/$n-raw.txt; mkdir -p "$R/pf-$wn"
        [ -s "$o" ] || { env BOX="${w#*=}" MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$c" > "$o.tmp" 2>> "$R/log/err.log" \
            </dev/null && mv "$o.tmp" "$o" || log "FAILED perframe $wn $n"; }
    done
    if [ "$HEDGE" = 1 ]; then
        o=$R/first/$n-raw.txt
        [ -s "$o" ] || { env T1422=1 "$CPU" "$PY" -I "$CHAT/first.py" "$c" > "$o.tmp" 2>> "$R/log/err.log" </dev/null \
            && mv "$o.tmp" "$o" || log "FAILED first $n"; }
        o=$R/bgkept/$n-raw.json
        [ -s "$o" ] || { "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" 2>> "$R/log/err.log" </dev/null | tail -1 > "$o.tmp" \
            && [ -s "$o.tmp" ] && mv "$o.tmp" "$o" || log "FAILED bgkept $n"; }
    fi
    series+=("$a s$s=$c")
    [ -s "$y" ] && grain+=("$a:$s=$y")
    case " $arms " in *" $a "*) ;; *) arms="$arms $a" ;; esac
    log "clip $n arm $a seed $s read"
done
[ ${#series[@]} -gt 0 ] || { log "no clip to read"; exit 0; }

# head-turn dip (rule line H): per-frame band c in the eye window, then the dip row
if [ ! -s "$R/series.txt" ] || [ "$(grep -c '^  c ' "$R/series.txt")" -lt ${#series[@]} ]; then
    env FRS=0-242 QUILL="$EYES" "$CPU" "$PY" -I /home/smarton/fasth3/private/sharp-chili/series.py "$PIC" "${series[@]}" \
        > "$R/series.txt.tmp" 2>> "$R/log/err.log" </dev/null && mv "$R/series.txt.tmp" "$R/series.txt" || log "FAILED series"
fi
ref=(); [ "$REF" != - ] && [ -s "$REF/dip/series-eyes.txt" ] && ref=("$REF/dip/series-eyes.txt")
"$PY" -I "$D/dip1448.py" "${ref[@]}" "$R/series.txt" > "$R/dip.txt" 2>> "$R/log/err.log" || log "FAILED dip"

# grain and saturation against S (rule lines G and C); one cache file per clip, so only new clips are computed
if [ ${#grain[@]} -gt 0 ]; then
    "$CPU" "$PY" -I "$D/grain1448.py" series "$GB" "$FIRST" "${grain[@]}" >> "$R/log/grain.log" 2>&1 </dev/null || log "FAILED grain series"
fi
list=$arms; [ "$REF" != - ] && list="S F$arms"     # S and F of 1422 are in the cache; on a new scene they are among $arms
# shellcheck disable=SC2086
"$PY" -I "$D/grain1448.py" table "$GB" S $list > "$R/grain.txt" 2>> "$R/log/err.log" && cp "$GB/table.json" "$R/grain.json" \
    || log "FAILED grain table"

# crop sheets, one per seed: eyes at CROPF (EZOOM), each window at 8/24/120 (2x); S and F of the same request beside the arms
for s in $(printf '%s\n' "${series[@]}" | sed -E 's/^[^ ]+ s([0-9]+)=.*/\1/' | sort -u); do
    lab=()
    if [ "$REF" != - ]; then
        for p in "S=$REF/clips/srv-ex4fl-10-f4-eu-s$s-raw.mp4" "F=$REF/clips/srv-ex4fl-10-f3r1-2e-s$s-raw.mp4"; do
            [ -s "${p#*=}" ] && lab+=("$p")
        done
    fi
    for e in "${series[@]}"; do
        case "$e" in *" s$s="*) lab+=("${e%% *}=${e#*=}") ;; esac
    done
    o=$R/crops/eyes-s$s.jpg
    [ -s "$o" ] || env CROP_FRAMES="$CROPF" BOX="$EYES" ZOOM="$EZOOM" "$CPU" "$PY" -I "$M5" crops "$FIRST" "$o" "${lab[@]}" \
        >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED eye crops s$s"
    for w in $WINS; do
        o=$R/crops/${w%%=*}-s$s.jpg
        [ -s "$o" ] || env CROP_FRAMES=8,24,120 BOX="${w#*=}" ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FIRST" "$o" "${lab[@]}" \
            >> "$R/log/crops.log" 2>&1 </dev/null || log "FAILED ${w%%=*} crops s$s"
    done
done

env OUT="$OUT" R="$R" REF="$REF" WINS="$WINS" HEDGE="$HEDGE" FLABEL="$FLABEL" PAT="$PAT" \
    "$PY" -I "$D/table1448.py" > "$R/ROWS.txt" 2>> "$R/log/err.log" || log "FAILED table"
log "post $name done: $(wc -l < "$R/ROWS.txt") table lines, $(ls "$R/crops" | wc -l) crop sheets"
echo "POST1448 $name DONE $(TZ=America/Los_Angeles date '+%H:%M %Z')"
