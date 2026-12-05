#!/bin/bash
# Task 1334: CPU rows of the Mystic 0.25 two-pass arms (C 8+3 served, A 8+4, F first+last 4+3) against TT Console.
# Everything goes through fasth3-cpu (one process at a time); the lossless frames are KEPT (until 2026-12-12).
# usage: post1334.sh <label> [main|bg|vb|all]     (default all: main rows and sheets, then background, then VBench)
# Each output is skipped when it exists, so a rerun resumes. $R/main.done marks the rows and sheets a verdict needs.
set -u
LABEL=${1:-a}
PART=${2:-all}
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
# the chain starts this script under fasth3-cpu (its lock on fd 8 inherited, nice 19, CPUs 16-23): give that lock back, so
# every command below takes it for itself and a later run's short CPU steps get their turn between them
exec 8>&-
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
D=/home/smarton/fasth3/data/t1334
SRC=$D/out/v1tm025
OLD=/home/smarton/fasth3/data/t1302/out/v1tm025     # job 615: seed 44, two passes 8+3 and one pass of 8 Euler forwards
EROS=/home/smarton/fasth3/data/t1317/out/v1t        # ErosMax two passes 8+3, seed 44 (a check of the chat's ErosMax row)
START=$D/frames/ex4-first.png
LAST=$D/frames/ex4-last.png
R=/home/smarton/fasth3/private/blur-mystic
M=$T/t1334/measure1334.py
BOX=100,330,320,240
SEEDS="44 42 43"
C=v1tm025-ex4s-10-f8-2p
A=v1tm025-ex4s-10-f8r4-2p
F=v1tm025-ex4fl-10-f4-2p
OLDC=v1tm025-ex4s-10-1344x768-f8-2p-s44
OLDE=v1tm025-ex4s-10-1344x768-f8-eu-s44
EROSC=v1t-ex4s-10-f8-2p-s44
mkdir -p "$R"/{clips,log,pf-fur,pf-m16,pf-m0,bd,first,sheets,pairs,bg,vb,sound}
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) $*" | tee -a "$R/log/post.log"; }
clip() { echo "$R/clips/$1.mp4"; }
dense() { if [ "$1" = 44 ]; then echo "$OLDE"; else echo "v1tm025-ex4s-10-f8-eu-s$1"; fi; }

names() {  # clips of a folder that are whole (record, frames, sound); warm-ups left out
    local d=$1 j b
    for j in "$d"/*-s4[234].json; do
        b=${j%.json}
        [ -s "$b.yuv" ] && [ -s "$b.aud.npy" ] && basename "$b"
    done
}

exports() {
    local src=$1 n todo=""
    shift
    for n in "$@"; do
        [ -s "$src/$n.json" ] && [ -s "$src/$n.yuv" ] && [ -s "$src/$n.aud.npy" ] || continue
        [ -s "$R/clips/$n.mp4" ] && [ -s "$R/clips/$n.sharp.mp4" ] || todo="$todo $n"
    done
    [ -z "$todo" ] && return 0
    # shellcheck disable=SC2086
    "$CPU" "$PY" -I "$M" export "$src" "$R" --sharp $todo >> "$R/log/export.log" 2>&1 || say "export of$todo ended rc $?"
}

tool() {  # folder, "ENV=..." words, tool, clip
    local o
    o="$R/$1/$(basename "$4" .mp4).txt"
    [ -s "$o" ] && return 0
    [ -s "$4" ] || return 0
    # shellcheck disable=SC2086
    local pic="$PIC"
    [ "$3" = first.py ] && pic=""       # first.py takes clips only
    if env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/tools.log"; then mv "$o.tmp" "$o"; else say "$3 ($2) on $(basename "$4") failed"; rm -f "$o.tmp"; fi
}

ours() { ls "$R"/clips/v1t*.mp4 2>/dev/null | grep -v '\.sharp\.mp4$'; }
ours_sharp() { ls "$R"/clips/v1t*.sharp.mp4 2>/dev/null; }
console() { for s in $SEEDS; do echo "$B1/ttc-s$s.mp4"; done; }
have() { [ -s "$(clip "$1")" ]; }
table() { local tmp="$R/TABLE.txt.tmp.$$.$RANDOM"; "$PY" -I "$T/t1334/table1334.py" > "$tmp" 2>> "$R/log/table.log" && mv "$tmp" "$R/TABLE.txt" || { say "table failed (log/table.log)"; rm -f "$tmp"; }; }  # not $BASHPID in the redirect: it expands in the forked child

main() {
    say "post $LABEL main: start"
    # shellcheck disable=SC2046
    exports "$SRC" $(names "$SRC")
    exports "$OLD" "$OLDC" "$OLDE"
    exports "$EROS" "$EROSC"
    say "exports: $(ours | wc -l) raw, $(ours_sharp | wc -l) sharpened"
    # the pass line first: the fur window, raw and sharpened, and Console's clips
    for c in $(console) $(ours) $(ours_sharp); do tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"; done
    table
    say "fur rows done"
    for c in $(console) $(ours) $(ours_sharp); do tool pf-m16 "MARGIN=16" perframe.py "$c"; done
    for c in $(console) $(ours); do tool pf-m0 "MARGIN=0" perframe.py "$c"; done
    for c in $(console) $(ours); do tool bd "MARGIN=16" bands.py "$c"; done
    for c in $(console) $(ours) $(ours_sharp); do tool first "T1334=1" first.py "$c"; done
    # shellcheck disable=SC2046
    "$CPU" "$PY" -I "$M" rows "$R" "$START" "$LAST" $(console) $(ours) $(ours_sharp) >> "$R/log/rows.log" 2>&1 || say "rows ended rc $?"
    # the sound saved before export
    if ! [ -s "$R/sound/runs.jsonl" ] || [ "$(wc -l < "$R/sound/runs.jsonl")" -lt "$(ls "$SRC"/*-s4[234].aud.npy 2>/dev/null | wc -l)" ]; then
        # shellcheck disable=SC2046
        "$CPU" "$PY" -I "$T/t1312/runs1312.py" $(ls "$SRC"/*-s4[234].aud.npy 2>/dev/null) "$OLD/$OLDC.aud.npy" > "$R/sound/runs.jsonl.tmp" 2>> "$R/log/sound.log" \
            && mv "$R/sound/runs.jsonl.tmp" "$R/sound/runs.jsonl" || say "sound runs ended rc $?"
    fi
    table
    say "rows done"
    # sheets and pairs only once the job's own clips are all in (the driver's end mark): a sheet made from a partial
    # job would be skipped later; SHEETS=1 forces them
    if [ -e "$SRC/done" ] || [ "${SHEETS:-0}" = 1 ]; then sheets; pairs; table; fi
    # the mark a wake waits for: only once the job's own clips are in, never on a dry run; with it one note of the
    # table's arithmetic lines (model-free; looks are not in it)
    if [ -e "$SRC/done" ] && ! [ -e "$R/main.done" ]; then
        : > "$R/main.done"
        "$T/harness/bin/ttp" note "task #1334 $(TZ=America/Los_Angeles date +%H:%M) PST: rows of blx04 job $(cat "$SRC/done" 2>/dev/null | head -c 12) are in $R/TABLE.txt (arithmetic only, looks still to do); fur window, raw export, arms C 8+3 served, A 8+4, F first+last 4+3 in this order: $(sed -n '/^== VERDICT ARITHMETIC/,$p' "$R/TABLE.txt" | grep 'a fur line raw' | sed 's/^ *a fur line raw: //' | cut -c1-200 | head -3 | tr '\n' ';' | head -c 640)" > /dev/null 2>> "$R/log/note.log" || say "note failed"
    fi
    say "post $LABEL main: done ($(ls "$SRC"/*-s4[234].yuv 2>/dev/null | wc -l) clips of the job; end mark $(ls "$SRC" 2>/dev/null | grep -cx 'done\|stopped'))"
}

sheets() {
    local s t items
    for s in $SEEDS; do
        have "$C-s$s" || continue        # no sheet without the served control (a dry run before the job)
        items="Console-s$s=$B1/ttc-s$s.mp4"
        have "$C-s$s" && items="$items C-8+3-s$s=$(clip "$C-s$s")"
        have "$A-s$s" && items="$items A-8+4-s$s=$(clip "$A-s$s")"
        have "$F-s$s" && items="$items F-fl-4+3-s$s=$(clip "$F-s$s")"
        # shellcheck disable=SC2086
        [ -s "$R/sheets/crops-s$s.jpg" ] || "$CPU" "$PY" -I "$M" crops "$R/sheets" "$PIC" "crops-s$s.jpg" "--box=$BOX" $items >> "$R/log/sheets.log" 2>&1 || say "crops s$s rc $?"
        have "$(dense "$s")" && items="$items dense-8-Euler-s$s=$(clip "$(dense "$s")")"
        for t in 8 24 120; do
            # shellcheck disable=SC2086
            [ -s "$R/sheets/grid-s$s-f$t.jpg" ] || "$CPU" "$PY" -I "$M" crops "$R/sheets" "$PIC" "grid-s$s-f$t.jpg" "--box=$BOX" "--frame=$t" --cols=3 $items >> "$R/log/sheets.log" 2>&1 || say "grid s$s f$t rc $?"
        done
        items="Console-s$s=$B1/ttc-s$s.mp4"
        have "$C-s$s" && items="$items C-8+3-raw-s$s=$(clip "$C-s$s") C-8+3-sharpened-s$s=$(clip "$C-s$s.sharp")"
        have "$A-s$s" && items="$items A-8+4-raw-s$s=$(clip "$A-s$s") A-8+4-sharpened-s$s=$(clip "$A-s$s.sharp")"
        for t in 8 24; do
            # shellcheck disable=SC2086
            [ -s "$R/sheets/sharp-s$s-f$t.jpg" ] || "$CPU" "$PY" -I "$M" crops "$R/sheets" "$PIC" "sharp-s$s-f$t.jpg" "--box=$BOX" "--frame=$t" --cols=3 $items >> "$R/log/sheets.log" 2>&1 || say "sharp grid s$s f$t rc $?"
        done
        if have "$C-s$s"; then
            have "$A-s$s" && { [ -s "$R/sheets/first12-A-s$s.jpg" ] || "$CPU" "$PY" -I "$M" first12 "$R/sheets" "first12-A-s$s.jpg" "C-8+3-s$s=$(clip "$C-s$s")" "A-8+4-s$s=$(clip "$A-s$s")" >> "$R/log/sheets.log" 2>&1 || say "first12 A s$s rc $?"; }
            have "$F-s$s" && { [ -s "$R/sheets/first12-F-s$s.jpg" ] || "$CPU" "$PY" -I "$M" first12 "$R/sheets" "first12-F-s$s.jpg" "C-8+3-s$s=$(clip "$C-s$s")" "F-fl-4+3-s$s=$(clip "$F-s$s")" >> "$R/log/sheets.log" 2>&1 || say "first12 F s$s rc $?"; }
        fi
        items=""
        for n in "$C" "$A" "$F"; do have "$n-s$s" && items="$items ${n#v1tm025-}-s$s=$(clip "$n-s$s")"; done
        # shellcheck disable=SC2086
        [ -z "$items" ] || [ -s "$R/sheets/window-s$s.jpg" ] || "$CPU" "$PY" -I "$M" window "$R/sheets" "window-s$s.jpg" "$BOX" $items >> "$R/log/sheets.log" 2>&1 || say "window s$s rc $?"
    done
    say "sheets: $(ls "$R/sheets" | wc -l) files"
}

pair() {  # label base arm
    have "$2" && have "$3" || return 0
    "$CPU" "$PY" -I "$M" pair "$R" "$1" "$(clip "$2")" "$(clip "$3")" >> "$R/log/pairs.log" 2>&1 || say "pair $1 rc $?"
}

pairs() {
    local s
    pair C615-s44 "$OLDC" "$C-s44"      # the same request as job 615: the same clip is expected
    for s in $SEEDS; do
        pair "A-s$s" "$C-s$s" "$A-s$s"
        pair "F-s$s" "$C-s$s" "$F-s$s"
        pair "Cd-s$s" "$(dense "$s")" "$C-s$s"
        pair "Ad-s$s" "$(dense "$s")" "$A-s$s"
    done
    say "pairs: $(wc -l < "$R/pairs.jsonl" 2>/dev/null) rows"
}

bg() {
    local s n
    : > "$R/bg/pairs.txt.tmp"
    for s in $SEEDS; do
        have "$(dense "$s")" || continue
        for n in "$C" "$A" "$F"; do
            have "$n-s$s" && echo "$n-s$s $(clip "$(dense "$s")") $(clip "$n-s$s")" >> "$R/bg/pairs.txt.tmp"
        done
    done
    if [ -s "$R/bg/pairs.txt.tmp" ] && ! cmp -s "$R/bg/pairs.txt.tmp" "$R/bg/pairs.txt"; then
        mv "$R/bg/pairs.txt.tmp" "$R/bg/pairs.txt"
        rm -f "$R/bg/rows.jsonl"
    fi
    rm -f "$R/bg/pairs.txt.tmp"
    # one call per seed (its dense side is read once); the tool skips labels already in the rows file
    for s in $SEEDS; do
        grep -- "-s$s " "$R/bg/pairs.txt" > "$R/bg/pairs-s$s.txt" 2>/dev/null || continue
        timeout 1200 "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs-s$s.txt" --out "$R/bg/rows.jsonl" --cell mystic >> "$R/log/bg.log" 2>&1 || say "bgstab seed $s ended rc $?"
    done
    table
    : > "$R/bg.done"
    say "background rows: $(wc -l < "$R/bg/rows.jsonl" 2>/dev/null)"
}

vb() {
    local s n
    : > "$R/vb/list.txt.tmp"
    for s in $SEEDS; do
        for n in "$C-s$s" "$A-s$s" "$F-s$s" "$(dense "$s")"; do
            have "$n" && echo "$(clip "$n") $n subject_consistency,background_consistency,imaging_quality $R/vb/$n.log" >> "$R/vb/list.txt.tmp"
        done
    done
    mv "$R/vb/list.txt.tmp" "$R/vb/list.txt"
    timeout 2700 "$T/harness/bin/fasth3-score" --list "$R/vb/list.txt" > "$R/log/vb.log" 2>&1 || say "VBench list ended rc $? (log/vb.log)"
    table
    : > "$R/vb.done"
    say "VBench rows: $(cat "$R"/vb/*.log 2>/dev/null | grep -c '^VB ')"
}

case "$PART" in
    main) main ;;
    bg) bg ;;
    vb) vb ;;
    all) main; if [ -e "$R/main.done" ]; then vb & bg; wait; table; else say "job's clips not all in: background and VBench wait"; fi ;;
    *) echo "usage: post1334.sh <label> [main|bg|vb|all]" >&2; exit 2 ;;
esac
say "post $LABEL $PART: end; frames kept under $SRC"
