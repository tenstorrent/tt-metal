#!/bin/bash
# post1402.sh <A|B> (task 1402): the CPU step of one scene, after its renders. For every clip on disk of the scene:
# serving's export steps on the lossless frames (task 1399's asserved.py, serving's code read only) and the raw
# x264 crf 17 export; perframe.py (subject window, whole frame, DET2, still region), bgkept.py and bands.py of
# /home/smarton/chat-run (read only) on both exports; this task's motion and tracker; the pairs with their frame
# difference x8, the 2x subject crops and the 25/50/75/100% strips; then the table with the rule's lines.
# Every heavy command goes through harness/bin/fasth3-cpu (one at a time, 4 threads, nice 19). Finished outputs are
# skipped, so a rerun resumes. Run it plain (not under fasth3-cpu): it takes the place per command.
set -u
S=${1:?usage: post1402.sh <A|B>}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-                              # an inherited fasth3-cpu lock is given back: each command takes its own
R=${T1402_R:-/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2}
D=${T1402_D:-/home/smarton/fasth3/data/t1402}
SEEDS=${T1402_SEEDS:-42,43,44}
export T1402_R=$R T1402_D=$D T1402_SEEDS=$SEEDS
ME=$T/t1402/measure1402.py; AS=$T/t1399/asserved.py; M5=$T/t1345/measure1345.py; PX=$T/t1361/pairs1361.py; LK=$T/t1380/look1380.py
CHAT=/home/smarton/chat-run
case $S in
A) CASE=ex6; DET=780,240,220,300; DET2=250,130,220,300; STILL= ;;
B) CASE=ex1; DET=590,525,90,155;  DET2=510,440,440,80;  STILL=300,60,660,170 ;;
H) CASE=ex4; DET=520,200,300,300; DET2=;                STILL=40,40,400,120 ;;      # test of the scripts only
*) echo "unknown scene $S"; exit 2 ;;
esac
PIC=$D/frames/$CASE-first.png
mkdir -p "$R/clips" "$R/log" "$R/bg" "$R/bands" "$R/pairs" "$R/crops" "$R/look"
log() { echo "[post1402 $S $(TZ=America/Los_Angeles date +%T)] $*"; }
[ -s "$PIC" ] || { log "FAILED: no start picture $PIC"; exit 1; }

names() {   # <label> <name> of every clip of the scene whose lossless frames are on disk
    local a s
    for a in mys:text lxf:r4tree lxf:r4text; do
        for s in ${SEEDS//,/ }; do
            [ -s "$D/out/${a%%:*}/${a%%:*}-$CASE-10-${a##*:}-s$s.yuv" ] && echo "${a%%:*} ${a%%:*}-$CASE-10-${a##*:}-s$s"
        done
    done
}

pf() {  # pf <window folder> <env> <clip>
    local o="$R/pf/$S/$1/$(basename "$3" .mp4).txt"
    [ -s "$o" ] && return 0
    mkdir -p "$R/pf/$S/$1"
    env $2 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$3" > "$o.tmp" 2>> "$R/log/pf-$S.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED perframe $1 $3"; rm -f "$o.tmp"; }
}

# 1. the exports
"$PY" -I "$AS" show > "$R/serving-steps.json.tmp" 2>> "$R/log/export-$S.err" && mv "$R/serving-steps.json.tmp" "$R/serving-steps.json" || { log "FAILED asserved show"; exit 1; }
args=()
while read -r lab n; do
    [ -s "$R/clips/$n-asserved.mp4" ] || args+=("$D/out/$lab/$n.yuv=$R/clips/$n-asserved.mp4")
done < <(names)
if [ ${#args[@]} -gt 0 ]; then
    "$CPU" "$PY" -I "$AS" export "$PIC" "$R/export.jsonl" "${args[@]}" 2>> "$R/log/export-$S.err" </dev/null || log "FAILED as-served export"
fi
while read -r lab n; do
    [ -s "$R/clips/$n-raw.mp4" ] || "$CPU" "$PY" -I "$M5" export "$D/out/$lab/$n.yuv" "$PIC" "$R/clips" --arms raw >> "$R/log/export-$S.log" 2>> "$R/log/export-$S.err" </dev/null || log "FAILED raw export $n"
done < <(names)
log "exports: $(names | wc -l) clips with frames; $(ls "$R/clips" | grep -c -- "-$CASE-10-.*-asserved.mp4$") as served, $(ls "$R/clips" | grep -c -- "-$CASE-10-.*-raw.mp4$") raw"

# 2. the shared measures on both exports
while read -r lab n; do
    for e in asserved raw; do
        c="$R/clips/$n-$e.mp4"
        [ -s "$c" ] || { log "MISSING $c"; continue; }
        pf subj  "BOX=$DET MARGIN=16" "$c"
        pf whole "MARGIN=16" "$c"
        [ -n "$DET2" ]  && pf det2  "BOX=$DET2 MARGIN=16" "$c"
        [ -n "$STILL" ] && pf still "BOX=$STILL MARGIN=16" "$c"
        if [ ! -s "$R/bg/$n-$e.json" ]; then
            r=$(env T1399=1 "$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" </dev/null 2>> "$R/log/bg-$S.err" | tail -1)
            case "$r" in \{*) echo "$r" > "$R/bg/$n-$e.json" ;; *) log "FAILED bgkept $n-$e" ;; esac
        fi
        if [ ! -s "$R/bands/$n-$e.txt" ]; then
            env MARGIN=16 "$CPU" "$PY" -I "$CHAT/bands.py" "$PIC" "$c" > "$R/bands/$n-$e.txt.tmp" 2>> "$R/log/bands-$S.err" </dev/null \
                && mv "$R/bands/$n-$e.txt.tmp" "$R/bands/$n-$e.txt" || { log "FAILED bands $n-$e"; rm -f "$R/bands/$n-$e.txt.tmp"; }
        fi
    done
done < <(names)
log "shared measures done"

# 3. this task's motion and tracker
"$CPU" "$PY" -I -B "$ME" motion "$S" >> "$R/log/measure-$S.log" 2>> "$R/log/measure-$S.err" </dev/null || log "FAILED motion"
"$CPU" "$PY" -I -B "$ME" track "$S"  >> "$R/log/measure-$S.log" 2>> "$R/log/measure-$S.err" </dev/null || log "FAILED track"

# 4. the look: pairs with the frame difference x8 below, 2x subject crops, strips at 25 / 50 / 75 / 100%
for s in ${SEEDS//,/ }; do
    a="$R/clips/mys-$CASE-10-text-s$s-asserved.mp4"; b="$R/clips/lxf-$CASE-10-r4tree-s$s-asserved.mp4"; c="$R/clips/lxf-$CASE-10-r4text-s$s-asserved.mp4"
    [ -s "$a" ] && [ -s "$b" ] || continue
    grep -q "\"$S-s$s-served-vs-recipe-asserved\"" "$R/pairs.jsonl" 2>/dev/null \
        || "$CPU" "$PY" -I "$PX" stats "$R" "$S-s$s-served-vs-recipe-asserved" "$a" "$b" >> "$R/log/pairs-$S.log" 2>> "$R/log/pairs-$S.err" </dev/null || log "FAILED pair stats s$s"
    o="$R/pairs/$S-$CASE-s$s-served-left-recipe-right.mp4"
    [ -s "$o" ] || "$CPU" "$PY" -I -B "$ME" pair "$o" "served Mystic 8+3 text-only $CASE s$s" "$a" "recipe full file + LightX2V 4+3 $CASE s$s" "$b" \
        >> "$R/log/pairs-$S.log" 2>> "$R/log/pairs-$S.err" </dev/null || log "FAILED pair video s$s"
    [ -s "$R/crops/$S-subject-s$s.png" ] || "$CPU" "$PY" -I -B "$ME" crops "$S" "$s" >> "$R/log/measure-$S.log" 2>> "$R/log/measure-$S.err" </dev/null || log "FAILED crops s$s"
    cols=("served=$a" "recipe=$b"); [ -s "$c" ] && cols+=("third=$c")
    [ -s "$R/look/$S-strip-s$s.jpg" ] || "$CPU" "$PY" -I "$LK" "$R/look/$S-strip-s$s.jpg" 60,120,180,9999 448 "${cols[@]}" >> "$R/log/look-$S.log" 2>> "$R/log/look-$S.err" </dev/null || log "FAILED strip s$s"
done
log "look files: $(ls "$R/pairs" | grep -c "^$S-") pairs, $(ls "$R/crops" | grep -c "^$S-") crop sheets, $(ls "$R/look" | grep -c "^$S-") strips"

# 5. the table
"$PY" -I -B "$ME" table "$S" > "$R/ROWS-$S.txt.tmp" 2>> "$R/log/measure-$S.err" && mv "$R/ROWS-$S.txt.tmp" "$R/ROWS-$S.txt" || { log "FAILED table"; exit 1; }
log "table $R/ROWS-$S.txt: $(grep -m 2 'VERDICT\|lines not read' "$R/ROWS-$S.txt" | tr '\n' ' ' | cut -c1-300)"
