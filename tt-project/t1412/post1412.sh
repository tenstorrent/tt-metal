#!/bin/bash
# Task 1412: exports, rows, table and crop sheets of the card-reference read of old Eros, as one fasth3-cpu call.
# The CPU chain (refchain1412.sh) holds this task's fasth3-cpu place for a whole forward, so this script sets
# cpu.want first: the chain then waits between two pieces until the file is gone.
#   post1412.sh         (after the chain ended it runs at once; while it runs, start it detached: it waits for a piece)
#   post1412.sh inner   the work itself, no place taken (only for the rows of the clips already on disk: seconds)
# The order is the rule's (RULE-CARDREF-OLDEROS.txt): Console's row first, as the check of the script (2.45 / 2.13
# at frames 8 / 24, to 0.02; exit 7 if not), then every other clip. Exit 4 export, 5 rows, 6 crops, 7 script check.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1412
P=/home/smarton/fasth3/private/blur-olderos/cardref
M=$ROOT/tt-project/t1412/measure1412.py
PIC=/home/smarton/chat-run/chili/ex4-first.jpg
CONSOLE=/home/smarton/chat-run/cb/b1/ttc-s44.mp4
TP=/home/smarton/fasth3/private/blur-olderos/twopass/clips
E8=/home/smarton/fasth3/private/blur-4step/clips/q7a-ex4fl-10-e8-s44.mp4
REF=$D/ref/ex4-s44-f39-card-olderos
py() { "$ROOT/python_env/bin/python" -I "$@"; }
if [ "${1:-}" != inner ]; then
    mkdir -p "$D"; touch "$D/cpu.want"
    trap 'rm -f "$D/cpu.want"' EXIT
    "$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$0" inner
    exit $?
fi
rm -f "$D/cpu.want"   # the place is ours now: the chain may queue for it again
mkdir -p "$P/clips" "$P/run" || exit 4
rm -f "$P/rows.jsonl.tmp"
py "$M" rows "$PIC" "$P/rows.jsonl.tmp" "console-lightx2v=$CONSOLE" || exit 5
py - "$P/rows.jsonl.tmp" <<'PY' || exit 7
import json, sys
d = json.loads(open(sys.argv[1]).readline())["fur"]["detail"]
ok = abs(d["8"] - 2.45) <= 0.02 and abs(d["24"] - 2.13) <= 0.02
print("script check: Console seed 44 fur detail at frames 8 / 24 = %.3f / %.3f against 2.45 / 2.13 on record: %s" % (d["8"], d["24"], "ok" if ok else "NOT within 0.02"))
sys.exit(0 if ok else 1)
PY
pairs=() card=()
if [ -s "$REF/frames/0038.png" ]; then
    [ -s "$P/clips/cpu-card-olderos.mp4" ] && [ -s "$P/clips/cpu-card-olderos.lossless.mkv" ] || py "$M" export-png "$REF/frames" cpu-card-olderos "$P/clips" || exit 4
    pairs+=("cpu-card-raw=$P/clips/cpu-card-olderos.mp4" "cpu-card-lossless=$P/clips/cpu-card-olderos.lossless.mkv")
    card=("cpu-card=$P/clips/cpu-card-olderos.mp4")
    cp -p "$REF"/done.json "$REF"/p1-done.json "$REF"/p2-done.json "$REF"/upscale.json "$REF"/frames.json "$REF"/pieces.log "$P/run/" 2>/dev/null
    (cd "$REF/frames" && sha256sum -- *.png) > "$P/run/frames.sha256"
fi
pairs+=("served-sv=$TP/q7a-ex4fl-10-sv-s44-raw.mp4" "dev-b41=$TP/q7a-ex4fl-10-b41-s44-raw.mp4" "dev-f24=$TP/q7a-ex4fl-10-f24-s44-raw.mp4" "dev-e8=$E8")
py "$M" rows "$PIC" "$P/rows.jsonl.tmp" "${pairs[@]}" || exit 5
mv "$P/rows.jsonl.tmp" "$P/rows.jsonl"
py "$M" table "$P/rows.jsonl" > "$P/table.txt.tmp" && mv "$P/table.txt.tmp" "$P/table.txt"
# 2x fur crops at frames 8 and 24: one sheet of everything, and three narrow ones for the look
py "$M" look "$P/crops-fur-f8-f24.jpg" 8,24 "$PIC" "${card[@]}" "served-sv=$TP/q7a-ex4fl-10-sv-s44-raw.mp4" "dev-b41=$TP/q7a-ex4fl-10-b41-s44-raw.mp4" "dev-f24=$TP/q7a-ex4fl-10-f24-s44-raw.mp4" "console-lightx2v=$CONSOLE" || exit 6
py "$M" look "$P/crops-fur-look-a.jpg" 8,24 "$PIC" "${card[@]}" "console-lightx2v=$CONSOLE" || exit 6
py "$M" look "$P/crops-fur-look-b.jpg" 8,24 "$PIC" "${card[@]}" "served-sv=$TP/q7a-ex4fl-10-sv-s44-raw.mp4" || exit 6
py "$M" look "$P/crops-fur-look-c.jpg" 8,24 "$PIC" "dev-b41=$TP/q7a-ex4fl-10-b41-s44-raw.mp4" "dev-f24=$TP/q7a-ex4fl-10-f24-s44-raw.mp4" || exit 6
(cd "$P" && sha256sum -- RULE-CARDREF-OLDEROS.txt rows.jsonl table.txt crops-*.jpg clips/* run/* 2>/dev/null; sha256sum -- "$PIC" "$CONSOLE" "${pairs[@]#*=}" | grep -v "$P/") > "$P/SHA256SUMS.txt.tmp" && mv "$P/SHA256SUMS.txt.tmp" "$P/SHA256SUMS.txt"
echo "post1412 ok: ${#pairs[@]} clip rows beside Console, card clip $([ ${#card[@]} -gt 0 ] && echo read || echo not there yet), $(date -u +%H:%M:%SZ)"
