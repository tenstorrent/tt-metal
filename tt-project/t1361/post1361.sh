#!/bin/bash
# post1361.sh LABEL: the CPU measurement step of task 1361, run by chain1361.sh after each blx04 render job.
#   v1tm025  Mystic: RULE-MYSTIC-ADD-1 rows of the arms e (2e, Euler both passes), d (2m, Euler small pass + LCM refine),
#            f (lc, one pass LCM) beside C (served 8+3, task 1334's clips) and D (one pass dense), M1 rows, sheets,
#            playable pairs, dark-s44.txt, seconds.txt. Result folder /home/smarton/fasth3/private/bg-kept/add1
#            (seeded once from task 1352's folder, which is only read, so unchanged clips are not measured again).
#   v1t      ErosMax 4 forwards: raw clips, fur window, whole frame, flicker, luma, head rows, M1, sheets, pairs, one
#            plain-column TABLE.txt. Result folder /home/smarton/fasth3/private/bg-kept/erosmax4
# Clips come from /home/smarton/fasth3/data/t1361/out/LABEL; a clip counts only when its .json, .yuv and .aud.npy exist.
# Every step copes with missing clips. Each output is skipped when it exists, so a rerun resumes (sheets carry a .key
# stamp and refresh when their set of rows changes; tables, seconds and dark are rewritten each time, they are cheap).
# One call at a time (flock). Every heavy command goes through harness/bin/fasth3-cpu, one at a time.
# The end mark /home/smarton/fasth3/data/t1361/post-LABEL.done is written at the end, also when steps failed; the log is
# post-LABEL.log. This script does not wait for the driver's done mark: it measures what is there.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give the inherited fasth3-cpu lock back: each command below takes it itself
LABEL=${1:-}
D=/home/smarton/fasth3/data/t1361
SRC=$D/out/$LABEL
BK=/home/smarton/fasth3/private/bg-kept
D52=/home/smarton/fasth3/data/t1352/out/v1tm025     # task 1352's clips (2m at seed 44, f8-sl, f8-eu)
C34=/home/smarton/fasth3/data/t1334/out/v1tm025     # job 750: the served 8+3 clips (C) and one pass dense at seeds 42, 43
OLD=/home/smarton/fasth3/data/t1302/out/v1tm025     # job 615: one pass dense at seed 44
OLD52=/home/smarton/fasth3/private/blur-mystic-1352 # read only: the seed of add1 and the clips of the sheet rows
START=$D/frames/ex4-first.png
LAST=$D/frames/ex4-last.png
M=$T/t1352/measure1352.py; M4=$T/t1334/measure1334.py; M5=$T/t1345/measure1345.py
TB=$T/t1361/table1361.py; PX=$T/t1361/pairs1361.py; SH=$T/t1361/sheet.py
BOX=100,330,320,240
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
TREE=f08d45a1ebf1
case "$LABEL" in
    v1tm025)
        KIND=mystic; R=$BK/add1; P=v1tm025-ex4s-10; CN=$P-f8-2p; SEEDS="44 42 43"; SRCS="$SRC $D52"; SHARP=--sharp
        # arm: clip stem and the label on sheets and in the pair names
        ARMS="f8-2e:e-eulerBoth f8-2m:d-eulerSmall f8-lc:f-onePassLCM" ;;
    v1t)
        KIND=erosmax; R=$BK/erosmax4; P=v1t-ex4s-10; CN=$P-f4-2p; SEEDS="43 42 44"; SRCS="$SRC"; SHARP=""
        ARMS="f4-2p:2p f4-eu:eu" ;;
    *) echo "usage: post1361.sh v1tm025|v1t" >&2; exit 2 ;;
esac
mkdir -p "$D"/{m1,sheets,tmp} "$BK/pairs" "$R"/{clips,log,pf-fur,pf-m16,first,sheets}
LOG=$D/post-$LABEL.log
FAILS=""
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) $*" | tee -a "$LOG"; }
fail() { FAILS="$FAILS $1;"; say "FAILED: $1"; }
anames() {  # the job's clips of the arms with frames and sound
    local s a n
    for s in $SEEDS; do
        for a in $ARMS; do n=$P-${a%%:*}-s$s; [ -n "$(srcof "$n")" ] && echo "$n"; done
    done
}
srcof() {  # folder holding a complete clip (json, frames, sound), first the job's own
    local d
    for d in $SRCS; do
        [ -s "$d/$1.json" ] && [ -s "$d/$1.yuv" ] && [ -s "$d/$1.aud.npy" ] && { echo "$d"; return 0; }
    done
    return 0
}
finish() {
    local rc=$? n=0 m=0 k=0 c tmp
    for c in $(anames); do
        n=$((n + 1))
        [ -s "$R/pf-m16/$c.txt" ] && m=$((m + 1))
        grep -qF -- "$R/clips/$c.mp4"$'\t' "$D/m1/arms.tsv" 2>/dev/null && k=$((k + 1))
    done
    tmp=$D/post-$LABEL.done.tmp
    echo "$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S PST') $LABEL clips $n measured $m m1 $k failed:${FAILS:- none} rc $rc" > "$tmp" && mv "$tmp" "$D/post-$LABEL.done"
    say "post $LABEL end: clips $n measured $m m1 $k failed:${FAILS:- none} rc $rc"
}
trap finish EXIT
exec 9>> "$D/post.lock"; flock 9    # one call at a time (also guards m1/arms.tsv): a second call waits for the first
rm -f "$D/post-$LABEL.done"    # a mark of an earlier call is not this call
say "post $LABEL: start ($KIND, $(anames | wc -l) clips of the job in $SRC)"

fresh() { [ -s "$1" ] && [ "$(cat "$1.key" 2>/dev/null)" = "$2" ]; }
have() { [ -s "$R/clips/$1.mp4" ]; }
clip() { echo "$R/clips/$1.mp4"; }
dn() { if [ "$1" = 44 ]; then echo "$P-1344x768-f8-eu-s44"; else echo "$P-f8-eu-s$1"; fi; }
dsrc() { if [ "$1" = 44 ]; then echo "$OLD"; else echo "$C34"; fi; }
jdate() { local f; for f in "$@"; do [ -s "$f" ] && { date -r "$f" '+%Y-%m-%d %H:%M'; return 0; }; done; echo "unknown"; }
table() {
    local tmp="$R/TABLE.txt.tmp.$$.$RANDOM"
    "$PY" -I "$TB" "$KIND" > "$tmp" 2>> "$R/log/table.log" && mv "$tmp" "$R/TABLE.txt" || { fail "table (log/table.log)"; rm -f "$tmp"; }
}
tool() {  # folder, "ENV=..." words, tool, clip
    local o pic="$PIC"
    o="$R/$1/$(basename "$4" .mp4).txt"; [ -s "$o" ] && return 0; [ -s "$4" ] || return 0
    [ "$3" = first.py ] && pic=""
    # shellcheck disable=SC2086
    if env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/tools.log"; then mv "$o.tmp" "$o"; else fail "$3 ($2) on $(basename "$4")"; rm -f "$o.tmp"; fi
}
exports() {  # source folder, names: raw (and sharpened, for Mystic) mp4 by the rule's export (task 1334's)
    local src=$1 n todo=""; shift
    for n in "$@"; do
        [ -s "$src/$n.json" ] && [ -s "$src/$n.yuv" ] && [ -s "$src/$n.aud.npy" ] || continue
        if [ -n "$SHARP" ]; then
            [ -s "$R/clips/$n.mp4" ] && [ -s "$R/clips/$n.sharp.mp4" ] || todo="$todo $n"
        else
            [ -s "$R/clips/$n.mp4" ] || todo="$todo $n"
        fi
    done
    [ -z "$todo" ] && return 0
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I "$M4" export "$src" "$R" $SHARP $todo >> "$R/log/export.log" 2>&1 || fail "export of$todo rc $?"
}
served() {  # source folder, names: task 1345's export, raw and as served (tone lift, pin, 8-frame fade)
    local src=$1 n; shift
    for n in "$@"; do
        [ -s "$src/$n.yuv" ] || continue
        [ -s "$R/as/$n-as8.mp4" ] && [ -s "$R/as/$n-raw.mp4" ] && continue
        "$CPU" "$PY" -I "$M5" export "$src/$n.yuv" "$START" "$R/as" --arms raw,as8 >> "$R/log/as.log" 2>&1 || fail "as-served export of $n rc $?"
    done
}
ours() { ls "$R"/clips/*.mp4 2>/dev/null | grep -v '\.sharp\.mp4$'; }
ours_sharp() { ls "$R"/clips/*.sharp.mp4 2>/dev/null; }
console() { local s; for s in $SEEDS; do [ -s "$B1/ttc-s$s.mp4" ] && echo "$B1/ttc-s$s.mp4"; done; }
m1() {  # M1 (bgkept.py) on one raw clip, one clip a call, stdin closed; rows are path<TAB>json in m1/arms.tsv
    local p=$1 r
    [ -s "$p" ] || return 0
    grep -qF -- "$p"$'\t' "$D/m1/arms.tsv" 2>/dev/null && return 0
    r=$("$CPU" "$PY" -I "$CHAT/bgkept.py" "$p" </dev/null 2>> "$D/m1/arms.err" | tail -1)
    case "$r" in
        "{"*) printf '%s\t%s\n' "$p" "$r" >> "$D/m1/arms.tsv" ;;
        *) fail "m1 on $(basename "$p")" ;;
    esac
}
pstats() {  # label, base clip, arm clip: PSNR and PCC rows in pairs.jsonl
    [ -s "$2" ] && [ -s "$3" ] || return 0
    grep -q "\"label\": \"$1\"" "$R/pairs.jsonl" 2>/dev/null && return 0
    "$CPU" "$PY" -I "$PX" stats "$R" "$1" "$2" "$3" >> "$R/log/pairs.log" 2>&1 || fail "pair stats $1 rc $?"
}
pvideo() {  # out mp4, left title, left clip, right title, right clip, left json, right json
    local out=$1
    [ -s "$3" ] && [ -s "$5" ] || return 0
    if ! [ -s "$out" ]; then
        "$CPU" "$PY" -I "$PX" video "$out" "$2" "$3" "$4" "$5" >> "$R/log/pairs.log" 2>&1 || { fail "pair video $(basename "$out") rc $?"; return 0; }
    fi
    # PAIRS.txt: one line a pair, rewritten when the pair is made again
    local f=$BK/pairs/PAIRS.txt line
    line="$(basename "$out")  left $3 (render json $6, rendered $(jdate "$6"))  right $5 (render json $7, rendered $(jdate "$7"))  box blx04  tree $TREE"
    { grep -v "^$(basename "$out")  " "$f" 2>/dev/null; echo "$line"; } > "$f.tmp" && mv "$f.tmp" "$f"
}
sheetk() {  # out, key, command...: run the command unless out was made for this key
    local out=$1 key=$2; shift 2
    fresh "$out" "$key" && return 0
    if "$@"; then printf '%s' "$key" > "$out.key"; else fail "$(basename "$out") rc $?"; fi
}
armsheet() {  # out jpg, LABEL=CLIP rows (only clips that exist), scaled to at most 1400 px wide
    local out=$1 key; shift
    [ $# -ge 3 ] || return 0    # the out name and at least two rows
    key=$(printf '%s\n' "$@")
    fresh "$out" "$key" && return 0
    if "$CPU" "$PY" -I "$SH" "$out.tmp.jpg" "$@" </dev/null >> "$R/log/sheets.log" 2>&1 \
        && "$CPU" "$PY" -I "$PX" shrink "$out.tmp.jpg" 1400 >> "$R/log/sheets.log" 2>&1; then
        mv "$out.tmp.jpg" "$out"; printf '%s' "$key" > "$out.key"
    else
        fail "sheet $(basename "$out")"; rm -f "$out.tmp.jpg"
    fi
}
ROWS=()
addrow() { [ -s "$2" ] && ROWS+=("$1=$2"); return 0; }
rowsof() {  # fills the rows file
    local c
    # shellcheck disable=SC2046
    "$CPU" "$PY" -I "$M4" rows "$R" "$START" "$LAST" $(ours) >> "$R/log/rows.log" 2>&1 || fail "rows rc $?"
}

# ---- Mystic: seed add1 from task 1352's folder (read only), once ----
seed() {
    [ -e "$R/seeded" ] && return 0
    mkdir -p "$R"/{src,as,fs-m16,fs-first,pf-fur-as,bg,sound}
    local d f RX='/clips/[^"]*(-f8-2p-s4[234]|-f8-eu-s4[234]|-f8-2m-s44)\.mp4"'
    local pat='-(f8-2p|f8-eu|1344x768-f8-eu)-s4[234]|-f8-2m-s44|^ttc-s4[234]'
    [ -d "$OLD52/clips" ] || { say "seed: $OLD52 not there, add1 is measured from scratch"; : > "$R/seeded"; return 0; }
    for d in clips as pf-fur pf-fur-as pf-m16 first; do
        for f in $(ls "$OLD52/$d" 2>/dev/null | grep -E -- "$pat"); do
            [ -e "$R/$d/$f" ] || cp -p "$OLD52/$d/$f" "$R/$d/$f" || fail "seed copy $d/$f"
        done
    done
    for d in fs-m16 fs-first; do [ -s "$OLD52/$d/S-s44.txt" ] && [ ! -e "$R/$d/S-s44.txt" ] && cp -p "$OLD52/$d/S-s44.txt" "$R/$d/S-s44.txt"; done
    local rw="s#/private/blur-mystic-1352/#/private/bg-kept/add1/#g"
    [ -s "$OLD52/rows.jsonl" ] && ! [ -e "$R/rows.jsonl" ] && grep -E -- "$RX" "$OLD52/rows.jsonl" | sed "$rw" > "$R/rows.jsonl"
    [ -s "$OLD52/pairs.jsonl" ] && ! [ -e "$R/pairs.jsonl" ] && grep -E -- '"label": "(d-eulerSmall-s44|Cd-s4[234])"' "$OLD52/pairs.jsonl" | sed "$rw" > "$R/pairs.jsonl"
    [ -s "$OLD52/bg/rows.jsonl" ] && ! [ -e "$R/bg/rows.jsonl" ] \
        && grep -E -- '"label": "[^"]*(-f8-2p-s4[234]|-f8-2m-s44)"' "$OLD52/bg/rows.jsonl" | sed "$rw" > "$R/bg/rows.jsonl"
    : > "$R/seeded"
    say "seeded add1 from task 1352: $(ls "$R/clips" | wc -l) clips, $(wc -l < "$R/rows.jsonl" 2>/dev/null) head rows, $(wc -l < "$R/pairs.jsonl" 2>/dev/null) pair rows, $(wc -l < "$R/bg/rows.jsonl" 2>/dev/null) background rows"
}

# ---- Mystic ----
se() {  # the Euler small pass alone (seed 44): its own export through measure1352 src (resized to 1344x768), then perframe and first
    local n=$P-f8-se-s44 y sz
    y=$SRC/$n.yuv
    [ -s "$SRC/$n.json" ] && [ -s "$y" ] || return 0
    if ! [ -s "$R/src/SE-s44.mp4" ]; then
        sz=$("$PY" -I -c 'import json,sys; w, h = json.load(open(sys.argv[1]))["size"]; print("%dx%d" % (w, h))' "$SRC/$n.json" 2>/dev/null) || sz=896x512
        "$CPU" "$PY" -I "$M" src "$R/src" SE-s44 "${sz:-896x512}" "$y" >> "$R/log/src.log" 2>&1 || fail "src SE-s44 rc $?"
    fi
    tool fs-m16 "MARGIN=16" perframe.py "$R/src/SE-s44.mp4"
    tool fs-first "T1352=1" first.py "$R/src/SE-s44.mp4"
}
arms_mystic() {
    say "post $LABEL arms: start"
    local c n s cn="" auds="" f
    for s in $SEEDS; do cn="$cn $CN-s$s"; done
    for n in $(anames); do exports "$(srcof "$n")" "$n"; done
    # shellcheck disable=SC2086
    exports "$C34" $cn "$(dn 42)" "$(dn 43)"
    exports "$OLD" "$(dn 44)"
    say "exports: $(ours | wc -l) raw, $(ours_sharp | wc -l) sharpened"
    for c in $(console) $(ours) $(ours_sharp); do tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"; done
    for c in $(console) $(ours); do tool pf-m16 "MARGIN=16" perframe.py "$c"; tool first "T1352=1" first.py "$c"; done
    se
    rowsof
    table
    for n in $(anames); do f=$(srcof "$n")/$n.aud.npy; [ -s "$f" ] && auds="$auds $f"; done
    for s in $SEEDS; do [ -s "$C34/$CN-s$s.aud.npy" ] && auds="$auds $C34/$CN-s$s.aud.npy"; done
    if [ -n "$auds" ] && { ! [ -s "$R/sound/runs.jsonl" ] || [ "$(wc -l < "$R/sound/runs.jsonl")" -lt "$(echo $auds | wc -w)" ]; }; then
        # shellcheck disable=SC2086
        "$CPU" "$PY" -I "$T/t1312/runs1312.py" $auds > "$R/sound/runs.jsonl.tmp" 2>> "$R/log/sound.log" \
            && mv "$R/sound/runs.jsonl.tmp" "$R/sound/runs.jsonl" || fail "sound runs rc $?"
    fi
    # as served under each raw row: reported, never judged
    for n in $(anames); do served "$(srcof "$n")" "$n"; done
    # shellcheck disable=SC2086
    served "$C34" $cn
    for c in "$R"/as/*-as8.mp4 "$R"/as/*-raw.mp4; do [ -s "$c" ] && tool pf-fur-as "BOX=$BOX MARGIN=16" perframe.py "$c"; done
    say "post $LABEL arms: done"
}
sheets_mystic() {
    local s a t stem lab items key
    for s in $SEEDS; do
        have "$CN-s$s" || continue
        items="Console-s$s=$B1/ttc-s$s.mp4 C-8+3-s$s=$(clip "$CN-s$s")"
        for a in $ARMS; do stem=${a%%:*}; lab=${a#*:}; have "$P-$stem-s$s" && items="$items $lab-s$s=$(clip "$P-$stem-s$s")"; done
        # shellcheck disable=SC2086
        sheetk "$R/sheets/crops-s$s.jpg" "$items" "$CPU" "$PY" -I "$M4" crops "$R/sheets" "$PIC" "crops-s$s.jpg" "--box=$BOX" $items >> "$R/log/sheets.log" 2>&1
        have "$(dn "$s")" && items="$items dense-8-Euler-s$s=$(clip "$(dn "$s")")"
        for t in 8 24 120; do
            # shellcheck disable=SC2086
            sheetk "$R/sheets/grid-s$s-f$t.jpg" "$items" "$CPU" "$PY" -I "$M4" crops "$R/sheets" "$PIC" "grid-s$s-f$t.jpg" "--box=$BOX" "--frame=$t" --cols=3 $items >> "$R/log/sheets.log" 2>&1
        done
        for a in $ARMS; do
            stem=${a%%:*}; lab=${a#*:}; have "$P-$stem-s$s" || continue
            key="C-8+3-s$s=$(clip "$CN-s$s") $lab-s$s=$(clip "$P-$stem-s$s")"
            # shellcheck disable=SC2086
            sheetk "$R/sheets/first12-$lab-s$s.jpg" "$key" "$CPU" "$PY" -I "$M4" first12 "$R/sheets" "first12-$lab-s$s.jpg" $key >> "$R/log/sheets.log" 2>&1
        done
        items="C-8+3-s$s=$(clip "$CN-s$s")"
        for a in $ARMS; do stem=${a%%:*}; lab=${a#*:}; have "$P-$stem-s$s" && items="$items $lab-s$s=$(clip "$P-$stem-s$s")"; done
        # shellcheck disable=SC2086
        sheetk "$R/sheets/window-s$s.jpg" "$items" "$CPU" "$PY" -I "$M4" window "$R/sheets" "window-s$s.jpg" "$BOX" $items >> "$R/log/sheets.log" 2>&1
    done
    say "sheets: $(ls "$R/sheets" | grep -c '\.jpg$') files"
}
pairs_mystic() {
    local s a stem lab base arm nm
    for s in $SEEDS; do
        base=$(clip "$CN-s$s")
        [ -s "$base" ] || continue
        pstats "Cd-s$s" "$(clip "$(dn "$s")")" "$base"
        for a in $ARMS; do
            stem=${a%%:*}; lab=${a#*:}; nm=${lab#*-}; arm=$(clip "$P-$stem-s$s")
            [ -s "$arm" ] || continue
            pstats "$lab-s$s" "$base" "$arm"
            pvideo "$BK/pairs/mystic-$nm-s$s.mp4" "served 8+3 seed $s" "$base" "$nm seed $s" "$arm" \
                "$C34/$CN-s$s.json" "$(srcof "$P-$stem-s$s")/$P-$stem-s$s.json"
        done
    done
    say "pairs: $(wc -l < "$R/pairs.jsonl" 2>/dev/null) rows, $(ls "$BK/pairs" | grep -c '^mystic-.*\.mp4$') mystic videos"
}
bg_mystic() {  # each arm and C against one pass dense of the seed (the tool skips labels already in the rows file)
    local s a n
    for s in $SEEDS; do
        have "$(dn "$s")" || continue
        : > "$R/bg/pairs-s$s.txt"
        for n in "$CN-s$s" $(for a in $ARMS; do echo "$P-${a%%:*}-s$s"; done); do
            have "$n" && ! grep -q "\"label\": \"$n\"" "$R/bg/rows.jsonl" 2>/dev/null && echo "$n $(clip "$(dn "$s")") $(clip "$n")" >> "$R/bg/pairs-s$s.txt"
        done
        [ -s "$R/bg/pairs-s$s.txt" ] || continue
        timeout 1500 "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs-s$s.txt" --out "$R/bg/rows.jsonl" --cell mystic >> "$R/log/bg.log" 2>&1 || fail "bgstab seed $s rc $?"
    done
    say "background rows: $(wc -l < "$R/bg/rows.jsonl" 2>/dev/null)"
}
armsheets_mystic() {
    local s a stem lab eu
    for s in $SEEDS; do
        ROWS=()
        eu=$OLD52/clips/$P-f8-eu-s$s.mp4; [ -s "$eu" ] || eu=$OLD52/clips/$(dn "$s").mp4
        addrow "chili" "$CHAT/drift3/chili-ex4-$s.mp4"
        addrow "served 8+3 own" "$OLD52/clips/$CN-s$s.mp4"
        addrow "one pass Euler own" "$eu"
        for a in $ARMS; do stem=${a%%:*}; lab=${a#*:}; addrow "${lab#*-} (${stem#f8-})" "$(clip "$P-$stem-s$s")"; done
        armsheet "$D/sheets/arms-s$s.jpg" "${ROWS[@]}"
    done
}
extras_mystic() {  # seconds.txt, dark-s44.txt
    local n s names="" cn="" tmp
    for n in $(anames); do names="$names $n"; done
    for s in $SEEDS; do cn="$cn $CN-s$s"; done
    tmp=$R/seconds.txt.tmp
    {
        # shellcheck disable=SC2086
        "$PY" -I "$TB" seconds "$SRC" $names
        echo
        echo "C, the served 8+3 of task 1334 (job 750), for the same comparison:"
        # shellcheck disable=SC2086
        "$PY" -I "$TB" seconds "$C34" $cn | tail -n +3
    } > "$tmp" 2>> "$R/log/table.log" && mv "$tmp" "$R/seconds.txt" || { fail "seconds.txt"; rm -f "$tmp"; }
    "$PY" -I "$TB" dark > "$R/dark-s44.txt.tmp" 2>> "$R/log/table.log" && mv "$R/dark-s44.txt.tmp" "$R/dark-s44.txt" || { fail "dark-s44.txt"; rm -f "$R/dark-s44.txt.tmp"; }
}
run_mystic() {
    seed
    arms_mystic
    sheets_mystic
    pairs_mystic
    bg_mystic
    local n
    for n in $(anames); do m1 "$(clip "$n")"; done
    m1 "$R/src/SE-s44.mp4"
    armsheets_mystic
    table
    extras_mystic
}

# ---- ErosMax 4 forwards ----
arms_erosmax() {
    local n c
    for n in $(anames); do exports "$(srcof "$n")" "$n"; done
    say "exports: $(ours | wc -l) raw"
    for c in $(ours); do tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"; done
    for c in $(ours); do tool pf-m16 "MARGIN=16" perframe.py "$c"; tool first "T1352=1" first.py "$c"; done
    rowsof
}
sheets_erosmax() {
    local s
    for s in $SEEDS; do
        ROWS=()
        addrow "served 11-28" "$CHAT/drift/turbo4-ex4-$s.mp4"
        addrow "served 12-05" "$CHAT/drift3/turbo4-ex4-$s.mp4"
        addrow "own one pass 4 Euler" "$(clip "$P-f4-eu-s$s")"
        addrow "own 4+3" "$(clip "$P-f4-2p-s$s")"
        armsheet "$D/sheets/erosmax4-s$s.jpg" "${ROWS[@]}"
    done
}
pairs_erosmax() {
    local s
    for s in $SEEDS; do
        pstats "eu-vs-2p-s$s" "$(clip "$P-f4-2p-s$s")" "$(clip "$P-f4-eu-s$s")"
        pvideo "$BK/pairs/erosmax4-s$s.mp4" "own 4+3 as served seed $s" "$(clip "$P-f4-2p-s$s")" "own one pass 4 Euler 11-28 recipe seed $s" "$(clip "$P-f4-eu-s$s")" \
            "$SRC/$P-f4-2p-s$s.json" "$SRC/$P-f4-eu-s$s.json"
    done
}
run_erosmax() {
    local n
    arms_erosmax
    for n in $(anames); do m1 "$(clip "$n")"; done
    sheets_erosmax
    pairs_erosmax
    table
}

case "$KIND" in
    mystic) run_mystic ;;
    erosmax) run_erosmax ;;
esac
say "post $LABEL: done"
