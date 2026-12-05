#!/bin/bash
# post1352.sh [label] [first|arms|rest|bg|vb|table|all]: the CPU part of task 1352 after its blx04 job (rule file:
# /home/smarton/fasth3/private/blur-mystic-1352/RULE-MYSTIC-ADD-3.txt, written before any clip was opened).
#   first  the flicker-source clips (S small pass, U upscaler's output, C 8+3 served, D one pass dense; native and
#          through 512p), perframe.py and first.py on each, the common-still-set view, swim against D, the table
#   arms   exports (raw, sharpened, as served), fur window, whole frame, first.py, head rows, sound, the table
#   rest   crop sheets, frames 0-11 sheets, playable pairs with PSNR and PCC
#   bg/vb  background stability against dense; VBench through fasth3-score
# Each output is skipped when it exists, so a rerun resumes. Every heavy command goes through harness/bin/fasth3-cpu
# (one at a time for the task). Sheets, pairs, background and VBench wait for the driver's end mark; FORCE=1 runs them
# on what is there. $R/first.done marks the flicker-source table, $R/main.done the rows a verdict needs.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give the inherited fasth3-cpu lock back: each command below takes it itself
LABEL=${1:-v1tm025}; WHAT=${2:-all}
D=/home/smarton/fasth3/data/t1352
SRC=$D/out/$LABEL
C34=/home/smarton/fasth3/data/t1334/out/v1tm025     # job 750: the served 8+3 clips (C) and one pass dense at seeds 42, 43
OLD=/home/smarton/fasth3/data/t1302/out/v1tm025     # job 615: one pass dense at seed 44
START=$D/frames/ex4-first.png
LAST=$D/frames/ex4-last.png
R=/home/smarton/fasth3/private/blur-mystic-1352
M=$T/t1352/measure1352.py; M4=$T/t1334/measure1334.py; M5=$T/t1345/measure1345.py
BOX=100,330,320,240
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
SEEDS="44 42 43"
P=v1tm025-ex4s-10
CN=$P-f8-2p
# arm: clip stem and the label on sheets
ARMS="f4-2p:a-4+3 f8d40-2p:b-r0.4 f8d50-2p:c-r0.5 f8-2m:d-eulerSmall f8d25-2p:d-r0.25 f8-2e:e-eulerBoth"
mkdir -p "$R"/{src,clips,as,log,fs-m16,fs-first,fs-bg,pf-fur,pf-fur-as,pf-m16,first,sheets,pairs,bg,vb,sound}
exec 9>> "$R/log/post.lock"; flock 9    # one post step at a time: a second call waits for the first

say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) $*" | tee -a "$R/log/post.log"; }
clip() { echo "$R/clips/$1.mp4"; }
have() { [ -s "$R/clips/$1.mp4" ]; }
dn() { if [ "$1" = 44 ]; then echo "$P-1344x768-f8-eu-s44"; else echo "$P-f8-eu-s$1"; fi; }
dsrc() { if [ "$1" = 44 ]; then echo "$OLD"; else echo "$C34"; fi; }
anames() {  # the job's 1344x768 clips with frames and sound (warm-ups and the 512p decodes are not arms)
    local j b
    for j in "$SRC"/*-s4[234].json; do
        b=${j%.json}; case "$b" in *-sl-*) continue ;; esac
        [ -s "$b.yuv" ] && [ -s "$b.aud.npy" ] && basename "$b"
    done
}
table() {
    local tmp="$R/TABLE.txt.tmp.$$.$RANDOM"
    "$PY" -I "$T/t1352/table1352.py" > "$tmp" 2>> "$R/log/table.log" && mv "$tmp" "$R/TABLE.txt" || { say "table failed (log/table.log)"; rm -f "$tmp"; }
}
tool() {  # folder, "ENV=..." words, tool, clip
    local o; o="$R/$1/$(basename "$4" .mp4).txt"; [ -s "$o" ] && return 0; [ -s "$4" ] || return 0
    local pic="$PIC"; [ "$3" = first.py ] && pic=""
    # shellcheck disable=SC2086
    if env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/tools.log"; then mv "$o.tmp" "$o"; else say "$3 ($2) on $(basename "$4") failed"; rm -f "$o.tmp"; fi
}

# ---- the flicker source ----
src1() {  # label, WxH, yuv, "--through" or ""
    [ -s "$3" ] || return 0
    [ -s "$R/src/$1.mp4" ] && { [ -z "$4" ] || [ -s "$R/src/$1-t512.mp4" ]; } && return 0
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I "$M" src "$R/src" "$1" "$2" "$3" $4 >> "$R/log/src.log" 2>&1 || say "src $1 rc $?"
}
common() {  # key, suffix of U C D ("" native, "-t512" through 512p)
    local s items k l f
    for s in $SEEDS; do
        items=""; k=""
        for l in S U C D; do
            f="$R/src/$l-s$s$2.mp4"; [ "$l" = S ] && f="$R/src/S-s$s.mp4"
            [ -s "$f" ] && { items="$items $l=$f"; k="$k$l"; }
        done
        [ ${#k} -ge 2 ] || continue
        grep -q "\"key\": \"$1-s$s-$k\"" "$R/fs-common.jsonl" 2>/dev/null && continue
        # shellcheck disable=SC2086
        "$CPU" "$PY" -I "$M" common "$R/fs-common.jsonl" "$1-s$s-$k" $items >> "$R/log/common.log" 2>&1 || say "common $1 s$s rc $?"
    done
}
fsbg() {  # swim of each stage clip against D of the seed (bgstab.py: dense's mask on both)
    local s l
    for s in $SEEDS; do
        : > "$R/fs-bg/pairs-s$s.txt"
        if [ -s "$R/src/D-s$s-t512.mp4" ]; then
            [ -s "$R/src/S-s$s.mp4" ] && echo "t512-S-s$s $R/src/D-s$s-t512.mp4 $R/src/S-s$s.mp4" >> "$R/fs-bg/pairs-s$s.txt"
            for l in U C; do [ -s "$R/src/$l-s$s-t512.mp4" ] && echo "t512-$l-s$s $R/src/D-s$s-t512.mp4 $R/src/$l-s$s-t512.mp4" >> "$R/fs-bg/pairs-s$s.txt"; done
        fi
        if [ -s "$R/src/D-s$s.mp4" ]; then
            for l in S U C; do [ -s "$R/src/$l-s$s.mp4" ] && echo "native-$l-s$s $R/src/D-s$s.mp4 $R/src/$l-s$s.mp4" >> "$R/fs-bg/pairs-s$s.txt"; done
        fi
        [ -s "$R/fs-bg/pairs-s$s.txt" ] || continue
        timeout 900 "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/fs-bg/pairs-s$s.txt" --out "$R/fs-bg/rows.jsonl" --cell mystic-stage >> "$R/log/fsbg.log" 2>&1 || say "bgstab stage clips seed $s ended rc $?"
    done
}
first() {
    say "post $LABEL first: start"
    local s c n=0
    for s in $SEEDS; do
        src1 "S-s$s" 896x512 "$SRC/$P-f8-sl-s$s.yuv" ""
        src1 "U-s$s" 1344x768 "$SRC/$P-f8d40-2p-s$s.u.yuv" --through
        src1 "C-s$s" 1344x768 "$C34/$CN-s$s.yuv" --through
        src1 "D-s$s" 1344x768 "$(dsrc "$s")/$(dn "$s").yuv" --through
    done
    for c in "$R"/src/*.mp4; do
        case "$c" in *.tmp.mp4) continue ;; esac
        tool fs-m16 "MARGIN=16" perframe.py "$c"; tool fs-first "T1352=1" first.py "$c"
    done
    table
    common t512 -t512
    common native ""
    table
    fsbg
    table
    for s in $SEEDS; do [ -s "$R/fs-m16/S-s$s.txt" ] && [ -s "$R/fs-m16/U-s$s-t512.txt" ] && n=$((n + 1)); done
    [ $n -lt 3 ] || : > "$R/first.done"
    say "post $LABEL first: done (S and U read on $n of 3 seeds; $(wc -l < "$R/fs-common.jsonl" 2>/dev/null) common rows, $(wc -l < "$R/fs-bg/rows.jsonl" 2>/dev/null) swim rows)"
}

# ---- the arms ----
exports() {  # source folder, names: raw and sharpened mp4 by the rule's export (task 1334's)
    local src=$1 n todo=""; shift
    for n in "$@"; do
        [ -s "$src/$n.json" ] && [ -s "$src/$n.yuv" ] && [ -s "$src/$n.aud.npy" ] || continue
        [ -s "$R/clips/$n.mp4" ] && [ -s "$R/clips/$n.sharp.mp4" ] || todo="$todo $n"
    done
    [ -z "$todo" ] && return 0
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I "$M4" export "$src" "$R" --sharp $todo >> "$R/log/export.log" 2>&1 || say "export of$todo ended rc $?"
}
served() {  # source folder, names: task 1345's export, raw and as served (tone lift, pin, 8-frame fade)
    local src=$1 n; shift
    for n in "$@"; do
        [ -s "$src/$n.yuv" ] || continue
        [ -s "$R/as/$n-as8.mp4" ] && [ -s "$R/as/$n-raw.mp4" ] && continue
        "$CPU" "$PY" -I "$M5" export "$src/$n.yuv" "$START" "$R/as" --arms raw,as8 >> "$R/log/as.log" 2>&1 || say "as-served export of $n rc $?"
    done
}
ours() { ls "$R"/clips/*.mp4 2>/dev/null | grep -v '\.sharp\.mp4$'; }
ours_sharp() { ls "$R"/clips/*.sharp.mp4 2>/dev/null; }
console() { local s; for s in $SEEDS; do [ -s "$B1/ttc-s$s.mp4" ] && echo "$B1/ttc-s$s.mp4"; done; }
arms() {
    say "post $LABEL arms: start"
    local c s cn="" auds=""
    for s in $SEEDS; do cn="$cn $CN-s$s"; done
    # shellcheck disable=SC2046,SC2086
    exports "$SRC" $(anames)
    # shellcheck disable=SC2086
    exports "$C34" $cn "$(dn 42)" "$(dn 43)"
    exports "$OLD" "$(dn 44)"
    say "exports: $(ours | wc -l) raw, $(ours_sharp | wc -l) sharpened"
    # the pass line first: the fur window, raw and sharpened, and Console's clips
    for c in $(console) $(ours) $(ours_sharp); do tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"; done
    table
    say "fur rows done"
    for c in $(console) $(ours); do tool pf-m16 "MARGIN=16" perframe.py "$c"; tool first "T1352=1" first.py "$c"; done
    table
    # shellcheck disable=SC2046
    "$CPU" "$PY" -I "$M4" rows "$R" "$START" "$LAST" $(ours) >> "$R/log/rows.log" 2>&1 || say "rows ended rc $?"
    # the sound saved before export
    for c in $(anames); do auds="$auds $SRC/$c.aud.npy"; done
    for s in $SEEDS; do auds="$auds $C34/$CN-s$s.aud.npy"; done
    if ! [ -s "$R/sound/runs.jsonl" ] || [ "$(wc -l < "$R/sound/runs.jsonl")" -lt "$(echo $auds | wc -w)" ]; then
        # shellcheck disable=SC2086
        "$CPU" "$PY" -I "$T/t1312/runs1312.py" $auds > "$R/sound/runs.jsonl.tmp" 2>> "$R/log/sound.log" \
            && mv "$R/sound/runs.jsonl.tmp" "$R/sound/runs.jsonl" || say "sound runs ended rc $?"
    fi
    table
    # as served under each raw row (addition of 08:25 PST 12-05): reported, never judged
    # shellcheck disable=SC2046,SC2086
    served "$SRC" $(anames)
    # shellcheck disable=SC2086
    served "$C34" $cn
    for c in "$R"/as/*-as8.mp4 "$R"/as/*-raw.mp4; do [ -s "$c" ] && tool pf-fur-as "BOX=$BOX MARGIN=16" perframe.py "$c"; done
    table
    say "post $LABEL arms: done ($(anames | wc -l) clips of the job; end mark $(ls "$SRC" 2>/dev/null | grep -cx 'done\|stopped'))"
}

# ---- sheets and pairs ----
sheets() {
    local s t a stem lab items
    for s in $SEEDS; do
        have "$CN-s$s" || continue
        items="Console-s$s=$B1/ttc-s$s.mp4 C-8+3-s$s=$(clip "$CN-s$s")"
        for a in $ARMS; do stem=${a%%:*}; lab=${a#*:}; have "$P-$stem-s$s" && items="$items $lab-s$s=$(clip "$P-$stem-s$s")"; done
        # shellcheck disable=SC2086
        [ -s "$R/sheets/crops-s$s.jpg" ] || "$CPU" "$PY" -I "$M4" crops "$R/sheets" "$PIC" "crops-s$s.jpg" "--box=$BOX" $items >> "$R/log/sheets.log" 2>&1 || say "crops s$s rc $?"
        have "$(dn "$s")" && items="$items dense-8-Euler-s$s=$(clip "$(dn "$s")")"
        for t in 8 24 120; do
            # shellcheck disable=SC2086
            [ -s "$R/sheets/grid-s$s-f$t.jpg" ] || "$CPU" "$PY" -I "$M4" crops "$R/sheets" "$PIC" "grid-s$s-f$t.jpg" "--box=$BOX" "--frame=$t" --cols=3 $items >> "$R/log/sheets.log" 2>&1 || say "grid s$s f$t rc $?"
        done
        for a in $ARMS; do
            stem=${a%%:*}; lab=${a#*:}; have "$P-$stem-s$s" || continue
            [ -s "$R/sheets/first12-$lab-s$s.jpg" ] || "$CPU" "$PY" -I "$M4" first12 "$R/sheets" "first12-$lab-s$s.jpg" "C-8+3-s$s=$(clip "$CN-s$s")" "$lab-s$s=$(clip "$P-$stem-s$s")" >> "$R/log/sheets.log" 2>&1 || say "first12 $lab s$s rc $?"
        done
        items="C-8+3-s$s=$(clip "$CN-s$s")"
        for a in $ARMS; do stem=${a%%:*}; lab=${a#*:}; have "$P-$stem-s$s" && items="$items $lab-s$s=$(clip "$P-$stem-s$s")"; done
        # shellcheck disable=SC2086
        [ -s "$R/sheets/window-s$s.jpg" ] || "$CPU" "$PY" -I "$M4" window "$R/sheets" "window-s$s.jpg" "$BOX" $items >> "$R/log/sheets.log" 2>&1 || say "window s$s rc $?"
    done
    say "sheets: $(ls "$R/sheets" | wc -l) files"
}
pair() {  # label, base name, arm name: PSNR and PCC of the arm against the base, and a playable pair
    grep -q "\"label\": \"$1\"" "$R/pairs.jsonl" 2>/dev/null && return 0
    have "$2" && have "$3" || return 0
    "$CPU" "$PY" -I "$M4" pair "$R" "$1" "$(clip "$2")" "$(clip "$3")" >> "$R/log/pairs.log" 2>&1 || say "pair $1 rc $?"
}
pairs() {
    local s a stem lab
    for s in $SEEDS; do
        for a in $ARMS; do stem=${a%%:*}; lab=${a#*:}; pair "$lab-s$s" "$CN-s$s" "$P-$stem-s$s"; done
        pair "Cd-s$s" "$(dn "$s")" "$CN-s$s"
    done
    say "pairs: $(wc -l < "$R/pairs.jsonl" 2>/dev/null) rows"
}
rest() { sheets; pairs; table; }

bg() {  # each arm and C against one pass dense of the seed
    local s a stem n
    for s in $SEEDS; do
        have "$(dn "$s")" || continue
        : > "$R/bg/pairs-s$s.txt"
        for n in "$CN-s$s" $(for a in $ARMS; do echo "$P-${a%%:*}-s$s"; done); do
            have "$n" && echo "$n $(clip "$(dn "$s")") $(clip "$n")" >> "$R/bg/pairs-s$s.txt"
        done
        [ -s "$R/bg/pairs-s$s.txt" ] || continue
        # the tool skips labels already in the rows file
        timeout 1500 "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs-s$s.txt" --out "$R/bg/rows.jsonl" --cell mystic >> "$R/log/bg.log" 2>&1 || say "bgstab seed $s ended rc $?"
    done
    table
    : > "$R/bg.done"
    say "background rows: $(wc -l < "$R/bg/rows.jsonl" 2>/dev/null)"
}
vb() {  # seed 44 first: the rows a verdict reads; the list resumes
    local s n a
    : > "$R/vb/list.txt.tmp"
    for s in $SEEDS; do
        for n in "$(dn "$s")" "$CN-s$s" $(for a in $ARMS; do echo "$P-${a%%:*}-s$s"; done); do
            have "$n" && echo "$(clip "$n") $n subject_consistency,background_consistency,imaging_quality $R/vb/$n.log" >> "$R/vb/list.txt.tmp"
        done
    done
    mv "$R/vb/list.txt.tmp" "$R/vb/list.txt"
    timeout 2700 "$T/harness/bin/fasth3-score" --list "$R/vb/list.txt" > "$R/log/vb.log" 2>&1 || say "VBench list ended rc $? (log/vb.log)"
    table
    : > "$R/vb.done"
    say "VBench rows: $(cat "$R"/vb/*.log 2>/dev/null | grep -c '^VB ')"
}
ready() { [ -e "$SRC/done" ] || [ "${FORCE:-0}" = 1 ]; }

case "$WHAT" in
    first) first ;;
    arms) arms ;;
    rest) rest ;;
    bg) bg ;;
    vb) exec 9>&-; vb ;;
    table) table ;;
    all)
        first; arms
        if ready; then
            rest; : > "$R/main.done"; bg
            exec 9>&-    # VBench can take long (its own places): the next post step need not wait for it
            vb; : > "$R/all.done"
        else
            say "the job's plan is not all kept: sheets, pairs, background and VBench wait (FORCE=1 runs them)"
        fi ;;
    *) echo "usage: post1352.sh [label] [first|arms|rest|bg|vb|table|all]" >&2; exit 2 ;;
esac
