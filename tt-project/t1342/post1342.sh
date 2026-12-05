#!/bin/bash
# Task 1342: exports, rows, table and crops sheet of every clip of the card-reference read that exists, as one
# fasth3-cpu call. The CPU chain (refchain1342.sh) holds this task's fasth3-cpu place for a whole forward, so this
# script sets cpu.want first: the chain then waits between two pieces until the file is gone.
#   post1342.sh        (start it detached: it may wait up to one forward for the place)
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1342
P=/home/smarton/fasth3/private/blur-cardref
M=$ROOT/tt-project/t1342/measure1342.py
PIC=/home/smarton/chat-run/chili/ex4-first.jpg
CONSOLE=/home/smarton/chat-run/cb/b1/ttc-s44.mp4
REF=$D/ref/ex4-s44-f22-card
py() { "$ROOT/python_env/bin/python" -I "$@"; }
if [ "${1:-}" != inner ]; then
    touch "$D/cpu.want"
    trap 'rm -f "$D/cpu.want"' EXIT
    "$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$0" inner
    exit $?
fi
rm -f "$D/cpu.want"   # the place is ours now: the chain may queue for it again
bash "$ROOT/tt-project/t1342/xdec1342.sh" full-card inner || echo "post1342: cross-decode rc $? (3: no latents yet)"
mkdir -p "$P/clips" || exit 4
pairs=() looks=()
if [ -s "$REF/frames/0021.png" ]; then
    [ -s "$P/clips/cpu-card.sharp.mp4" ] || py "$M" export-png "$REF/frames" cpu-card "$P/clips" || exit 4
    pairs+=("cpu-card=$P/clips/cpu-card.mp4" "cpu-card+sharp=$P/clips/cpu-card.sharp.mp4"); looks+=("cpu-card=$P/clips/cpu-card.mp4")
fi
if [ -s "$D/out/xdec/full-card/xdec.json" ]; then  # the all-off twin's latents through the reference VAE on CPU (xdec1342.sh)
    [ -s "$P/clips/xdec-full-card.sharp.mp4" ] || py "$M" export-png "$D/out/xdec/full-card/frames" xdec-full-card "$P/clips" || exit 4
    pairs+=("dev-alloff-latents-ref-vae=$P/clips/xdec-full-card.mp4" "dev-alloff-latents-ref-vae+sharp=$P/clips/xdec-full-card.sharp.mp4")
    looks+=("dev-alloff-latents-ref-vae=$P/clips/xdec-full-card.mp4")
fi
for row in "dev-card-alloff full-card" "dev-card-served srv-card" "dev-stream4 srv-stream4" "dev-cardfl-alloff full-cardfl" "dev-cardfl-served srv-cardfl"; do
    set -- $row
    src=$D/out/${2%%-*}
    [ -s "$src/$2.yuv" ] && [ -s "$src/$2.json" ] || continue
    [ -s "$P/clips/$2.sharp.mp4" ] || py "$M" export "$src" "$2" "$P/clips" || exit 4
    pairs+=("$1=$P/clips/$2.mp4" "$1+sharp=$P/clips/$2.sharp.mp4"); looks+=("$1=$P/clips/$2.mp4")
done
: "${#pairs[@]} clip rows beside Console (none yet: the Console row alone, as the check of the script)"
rm -f "$P/rows.jsonl.tmp"
py "$M" rows "$PIC" "$P/rows.jsonl.tmp" "console-lightx2v=$CONSOLE" "${pairs[@]}" || exit 5
mv "$P/rows.jsonl.tmp" "$P/rows.jsonl"
py "$M" table "$P/rows.jsonl" > "$P/table.txt.tmp" && mv "$P/table.txt.tmp" "$P/table.txt"
py "$M" look "$P/crops-fur-f8-f16-f21.jpg" 8,16,21 "$PIC" "console-lightx2v=$CONSOLE" "${looks[@]}" || exit 6
echo "post1342 ok: $(( ${#pairs[@]} / 2 )) clips, $(date -u +%H:%M:%SZ)"
