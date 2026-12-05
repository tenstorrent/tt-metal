#!/bin/bash
# post1372.sh <label> (task 1372): the CPU post step of a part, safe to run again (what exists is kept).
#   v1t                    part B, ErosMax 4-step arms   -> /home/smarton/fasth3/private/bg-kept/t1372/erosmax4
#   v1nm025lx | v1nm025hf  part A, full-file Mystic arms -> /home/smarton/fasth3/private/bg-kept/t1372/mystic
# Per part: the rule's export (task 1334's: x264 veryfast crf 17 mbtree=0, raw and sharpened), perframe.py on the head
# window, the chest-fur window and the whole frame, first.py, the head row, bgkept.py (M1), strips at frames
# 0/60/121/182/242 and a closer sheet of the sign at frames 121 and 242, same-noise pairs (served arm left), the
# as-served export, and TABLE.txt (table1372.py). The served arm and TT Console's clips are measured the same way.
# A copy of task 1361's post1361.sh (its ErosMax path) with the arms as a list; chat-run is only read.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
exec 8>&-    # give the inherited fasth3-cpu lock back: each command below takes it itself
LABEL=${1:-}
D=/home/smarton/fasth3/data/t1372
BK=/home/smarton/fasth3/private/bg-kept/t1372
C61=/home/smarton/fasth3/data/t1361/out/v1tm025    # task 1361's served Mystic 8+3 clips (its control C), same noise
START=$D/frames/ex4-first.png; LAST=$D/frames/ex4-last.png
M4=$T/t1334/measure1334.py; M5=$T/t1345/measure1345.py
TB=$T/t1372/table1372.py; PX=$T/t1361/pairs1361.py; SH=$T/t1361/sheet.py
BOX=100,330,320,240; CHEST=270,520,120,90
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; B1=$CHAT/cb/b1
TREE=f08d45a1ebf1
SEEDS="43 42 44"
SHARP=--sharp
case "$LABEL" in
    v1t) PART=B; R=$BK/erosmax4; CN=v1t-ex4s-10-f4-2p; SRCS="$D/out/v1t"
        ARMS="v1t-ex4s-10-f4-2p|served v1t-ex4s-10-f4-eu|eu v1t-ex4s-10-f4-2m|euS v1t-ex4s-10-f4-2e|euB v1t-ex4s-10-f6-2p|six" ;;
    v1nm025lx|v1nm025hf) PART=A; R=$BK/mystic; CN=v1tm025-ex4s-10-f8-2p; SRCS="$D/out/v1nm025lx $D/out/v1nm025hf $C61"
        ARMS="v1tm025-ex4s-10-f8-2p|served v1nm025lx-ex4s-10-f4-eu|lx4 v1nm025lx-ex4s-10-f4-2p|lx4x2 v1nm025lx-ex4s-10-f4-2m|lx4x2m v1nm025hf-ex4s-10-f8-eu|hf8" ;;
    *) echo "usage: post1372.sh v1t|v1nm025lx|v1nm025hf" >&2; exit 2 ;;
esac
title() {
    case "$1" in
        served) if [ $PART = B ]; then echo "ErosMax 4+3 as served"; else echo "Mystic 8+3 as served"; fi ;;
        eu) echo "ErosMax one pass 4 Euler" ;;
        euS) echo "ErosMax 4+3 Euler small LCM refine" ;;
        euB) echo "ErosMax 4+3 Euler both" ;;
        six) echo "ErosMax 6+3 LCM" ;;
        lx4) echo "full Mystic LightX2V 4 one pass" ;;
        lx4x2) echo "full Mystic LightX2V 4+3 LCM" ;;
        lx4x2m) echo "full Mystic LightX2V 4+3 Euler small" ;;
        hf8) echo "full Mystic HyperFlow 8 one pass" ;;
    esac
}
mkdir -p "$D"/{m1,tmp} "$BK/pairs" "$R"/{clips,log,pf-fur,pf-chest,pf-m16,pf-fur-sharp,pf-fur-as,first,sheets,console,as}
LOG=$D/post-$PART.log
FAILS=""
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) $*" | tee -a "$LOG"; }
fail() { FAILS="$FAILS $1;"; say "FAILED: $1"; }
srcof() {  # folder holding a complete clip (json, frames, sound; the json a minute old, so no clip a job still writes)
    local d
    for d in $SRCS; do
        [ -s "$d/$1.json" ] && [ -s "$d/$1.yuv" ] && [ -s "$d/$1.aud.npy" ] && [ -n "$(find -L "$d/$1.json" -mmin +1 2>/dev/null)" ] && { echo "$d"; return 0; }
    done
    return 0
}
anames() {  # the part's clips with frames and sound
    local s a n
    for s in $SEEDS; do
        for a in $ARMS; do n=${a%%|*}-s$s; [ -n "$(srcof "$n")" ] && echo "$n"; done
    done
}
finish() {
    local rc=$? n=0 m=0 k=0 c tmp
    for c in $(anames); do
        n=$((n + 1))
        [ -s "$R/pf-m16/$c.txt" ] && m=$((m + 1))
        grep -qF -- "$R/clips/$c.mp4"$'\t' "$D/m1/arms.tsv" 2>/dev/null && k=$((k + 1))
    done
    tmp=$D/post-$PART.done.tmp
    echo "$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S PST') part $PART ($LABEL) clips $n measured $m m1 $k failed:${FAILS:- none} rc $rc" > "$tmp" && mv "$tmp" "$D/post-$PART.done"
    say "post $LABEL end: clips $n measured $m m1 $k failed:${FAILS:- none} rc $rc"
}
trap finish EXIT
exec 9>> "$D/post.lock"; flock 9    # one call at a time (also guards m1/arms.tsv): a second call waits for the first
rm -f "$D/post-$PART.done"    # a mark of an earlier call is not this call
say "post $LABEL: start (part $PART, $(anames | wc -l) clips with frames)"

fresh() { [ -s "$1" ] && [ "$(cat "$1.key" 2>/dev/null)" = "$2" ]; }
clip() { echo "$R/clips/$1.mp4"; }
jdate() { local f; for f in "$@"; do [ -s "$f" ] && { date -r "$f" '+%Y-%m-%d %H:%M'; return 0; }; done; echo "unknown"; }
table() {
    local tmp="$R/TABLE.txt.tmp.$$.$RANDOM"
    "$PY" -I "$TB" table "$PART" > "$tmp" 2>> "$R/log/table.log" && mv "$tmp" "$R/TABLE.txt" || { fail "table (log/table.log)"; rm -f "$tmp"; }
}
tool() {  # folder, "ENV=..." words, tool, clip
    local o pic="$PIC"
    o="$R/$1/$(basename "$4" .mp4).txt"; [ -s "$o" ] && return 0; [ -s "$4" ] || return 0
    [ "$3" = first.py ] && pic=""
    # shellcheck disable=SC2086
    if env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/tools.log"; then mv "$o.tmp" "$o"; else fail "$3 ($2) on $(basename "$4")"; rm -f "$o.tmp"; fi
}
exports() {  # source folder, names: raw and sharpened mp4 by the rule's export (task 1334's)
    local src=$1 n todo=""; shift
    for n in "$@"; do
        [ -s "$src/$n.json" ] && [ -s "$src/$n.yuv" ] && [ -s "$src/$n.aud.npy" ] || continue
        [ -s "$R/clips/$n.mp4" ] && [ -s "$R/clips/$n.sharp.mp4" ] || todo="$todo $n"
    done
    [ -z "$todo" ] && return 0
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I "$M4" export "$src" "$R" $SHARP $todo >> "$R/log/export.log" 2>&1 || fail "export of$todo rc $?"
}
served() {  # source folder, name: task 1345's export, raw and as served (tone lift, pin, 8-frame fade)
    local src=$1 n=$2
    [ -s "$src/$n.yuv" ] || return 0
    [ -s "$R/as/$n-as8.mp4" ] && [ -s "$R/as/$n-raw.mp4" ] && return 0
    "$CPU" "$PY" -I "$M5" export "$src/$n.yuv" "$START" "$R/as" --arms raw,as8 >> "$R/log/as.log" 2>&1 || fail "as-served export of $n rc $?"
}
ours() { ls "$R"/clips/*.mp4 2>/dev/null | grep -v '\.sharp\.mp4$'; }
console() { local s; for s in $SEEDS; do [ -s "$B1/ttc-s$s.mp4" ] && echo "$B1/ttc-s$s.mp4"; done; }
m1() {  # M1 (bgkept.py) on one clip, one clip a call, stdin closed; rows are path<TAB>json in m1/arms.tsv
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
    local f=$BK/pairs/PAIRS.txt line
    line="$(basename "$out")  left $3 (render json $6, rendered $(jdate "$6"))  right $5 (render json $7, rendered $(jdate "$7"))  box blx04  tree $TREE"
    { grep -v "^$(basename "$out")  " "$f" 2>/dev/null; echo "$line"; } > "$f.tmp" && mv "$f.tmp" "$f"
}
armsheet() {  # out jpg, sheet.py words and LABEL=CLIP rows, scaled to at most 1400 px wide
    local out=$1 key; shift
    [ $# -ge 4 ] || return 0
    key=$(printf '%s\n' "$@")
    fresh "$out" "$key" && return 0
    if "$CPU" "$PY" -I "$SH" "$out.tmp.jpg" "$@" </dev/null >> "$R/log/sheets.log" 2>&1 \
        && "$CPU" "$PY" -I "$PX" shrink "$out.tmp.jpg" 1400 >> "$R/log/sheets.log" 2>&1; then
        mv "$out.tmp.jpg" "$out"; printf '%s' "$key" > "$out.key"
    else
        fail "sheet $(basename "$out")"; rm -f "$out.tmp.jpg"
    fi
}
topsheet() {  # out jpg, frame, LABEL=CLIP rows: the top 60% of that frame at half size, three a row
    local out=$1 f=$2 key; shift 2
    [ $# -ge 2 ] || return 0
    key=$(printf '%s\n' "$f" "$@")
    fresh "$out" "$key" && return 0
    if "$CPU" "$PY" -I "$TB" top "$out.tmp.jpg" "$f" "$@" </dev/null >> "$R/log/sheets.log" 2>&1; then
        mv "$out.tmp.jpg" "$out"; printf '%s' "$key" > "$out.key"
    else
        fail "sheet $(basename "$out")"; rm -f "$out.tmp.jpg"
    fi
}
ROWS=()
addrow() { [ -s "$2" ] && ROWS+=("$1=$2"); return 0; }
sheets() {
    local s a f
    for s in $SEEDS; do
        ROWS=(); addrow "TT Console LightX2V" "$B1/ttc-s$s.mp4"
        for a in $ARMS; do addrow "$(title "${a##*|}")" "$(clip "${a%%|*}-s$s")"; done
        armsheet "$R/sheets/strip-s$s.jpg" --frames 0,60,121,182,242 "${ROWS[@]}"
        for f in 121 242; do topsheet "$R/sheets/top-s$s-f$f.jpg" "$f" "${ROWS[@]}"; done
    done
}
pairs() {
    local s a st tg
    for s in $SEEDS; do
        for a in $ARMS; do
            st=${a%%|*}; tg=${a##*|}
            case "$tg" in served|eu) continue ;; esac
            pstats "$tg-vs-served-s$s" "$(clip "$CN-s$s")" "$(clip "$st-s$s")"
            pvideo "$BK/pairs/$PART-$tg-s$s.mp4" "$(title served) seed $s" "$(clip "$CN-s$s")" "$(title "$tg") seed $s" "$(clip "$st-s$s")" \
                "$(srcof "$CN-s$s")/$CN-s$s.json" "$(srcof "$st-s$s")/$st-s$s.json"
        done
    done
}

NAMES=$(anames)
for n in $NAMES; do exports "$(srcof "$n")" "$n"; done
say "exports: $(ours | wc -l) raw"
for c in $(ours) $(console); do
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool pf-chest "BOX=$CHEST MARGIN=16" perframe.py "$c"
    tool pf-m16 "MARGIN=16" perframe.py "$c"
    tool first "T1352=1" first.py "$c"
    m1 "$c"
done
# shellcheck disable=SC2046
"$CPU" "$PY" -I "$M4" rows "$R" "$START" "$LAST" $(ours) >> "$R/log/rows.log" 2>&1 || fail "rows rc $?"
# shellcheck disable=SC2046
[ -s "$R/console/rows.jsonl" ] || "$CPU" "$PY" -I "$M4" rows "$R/console" "$START" "$LAST" $(console) >> "$R/log/rows.log" 2>&1 || fail "console rows rc $?"
table
say "measures and table done"
sheets
say "sheets done"
pairs
say "pairs done"
for n in $NAMES; do
    tool pf-fur-sharp "BOX=$BOX MARGIN=16" perframe.py "$R/clips/$n.sharp.mp4"
    served "$(srcof "$n")" "$n"
    tool pf-fur-as "BOX=$BOX MARGIN=16" perframe.py "$R/as/$n-as8.mp4"
done
table
say "post $LABEL: done"
