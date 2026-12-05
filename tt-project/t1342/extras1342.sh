#!/bin/bash
# Task 1342: the second views the coordinator added at 12:15 and 12:45 PST 12-05, on every clip of the card-reference
# read that exists (the device twins now, the CPU card clip once post1342.sh exported it), as one fasth3-cpu call:
#   chest-fur rows (BOX=270,520,120,90) beside the head window, TT Console's three 10 s clips on both windows,
#   2x crops of the chest window and small head-window sheets for the look, task 1360's pulse measure on the first 22
#   frames (lossless and both exports; three 243-frame clips of task 1360 and Console's as the check of that read),
#   and the pass-2 latents of the CPU run beside the twins'.
# No render, no device. Each step is tried even when one before it failed; the exit code counts the failures.
#   extras1342.sh        (start it detached: it may wait up to one forward of refchain1342.sh for the place)
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1342
P=/home/smarton/fasth3/private/blur-cardref
T=$ROOT/tt-project/t1342
M=$T/measure1342.py
PIC=/home/smarton/chat-run/chili/ex4-first.jpg
CB=/home/smarton/chat-run/cb/b1
C1360=/home/smarton/fasth3/data/t1360/out/v1t
REF=$D/ref/ex4-s44-f22-card
CHEST=270,520,120,90
py() { "$ROOT/python_env/bin/python" -I "$@"; }
if [ "${1:-}" != inner ]; then
    touch "$D/cpu.want"
    trap 'rm -f "$D/cpu.want"' EXIT
    "$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$0" inner
    exit $?
fi
rm -f "$D/cpu.want"   # the place is ours now: the chain may queue for it again
bad=0
step() { local name=$1 rc; shift; "$@"; rc=$?; [ "$rc" = 0 ] || { bad=$((bad + 1)); echo "extras1342: step '$name' failed, rc $rc"; }; }

pairs=() looks=() pulse=()
add() {  # label, name of the export in clips/, the lossless source
    [ -s "$P/clips/$2.mp4" ] && [ -s "$P/clips/$2.sharp.mp4" ] || return 0
    pairs+=("$1=$P/clips/$2.mp4" "$1+sharp=$P/clips/$2.sharp.mp4"); looks+=("$1=$P/clips/$2.mp4")
    [ -e "$3" ] && pulse+=("$1 lossless=$3")
    pulse+=("$1 mp4=$P/clips/$2.mp4" "$1 mp4+sharp=$P/clips/$2.sharp.mp4")
}
add cpu-card cpu-card "$REF/frames"
add dev-alloff-latents-ref-vae xdec-full-card "$D/out/xdec/full-card/frames"
add dev-card-alloff full-card "$D/out/full/full-card.yuv"
add dev-card-served srv-card "$D/out/srv/srv-card.yuv"
add dev-stream4 srv-stream4 "$D/out/srv/srv-stream4.yuv"
add dev-cardfl-alloff full-cardfl "$D/out/full/full-cardfl.yuv"
add dev-cardfl-served srv-cardfl "$D/out/srv/srv-cardfl.yuv"
has() { local l; for l in "${looks[@]}"; do [ "${l%%=*}" = "$1" ] && { echo "$l"; return 0; }; done; return 1; }

chest_rows() {
    rm -f "$P/rows-chest.jsonl.tmp"
    BOX=$CHEST MARGIN=16 py "$M" rows "$PIC" "$P/rows-chest.jsonl.tmp" "console-lightx2v=$CB/ttc-s44.mp4" "${pairs[@]}" > /dev/null || return 1
    mv "$P/rows-chest.jsonl.tmp" "$P/rows-chest.jsonl"
    py "$T/chest1342.py" table "$P/rows-chest.jsonl" "$P/rows.jsonl" > "$P/table-chest.txt.tmp" && mv "$P/table-chest.txt.tmp" "$P/table-chest.txt"
}
console_rows() {
    for box in 100,330,320,240 "$CHEST"; do
        echo "BOX=$box MARGIN=16"
        BOX=$box MARGIN=16 py /home/smarton/chat-run/perframe.py "$PIC" "$CB/ttc-s44.mp4" "$CB/ttc-s42.mp4" "$CB/ttc-s43.mp4" || return 1
    done > "$P/console-3seeds.txt.tmp"
    mv "$P/console-3seeds.txt.tmp" "$P/console-3seeds.txt"
    py "$T/chest1342.py" console "$P/console-3seeds.txt" > "$P/table-console.txt.tmp" && mv "$P/table-console.txt.tmp" "$P/table-console.txt"
}
sheets() {
    BOX=$CHEST py "$M" look "$P/crops-chest-f8-f16-f21.jpg" 8,16,21 "$PIC" "console-lightx2v=$CB/ttc-s44.mp4" "${looks[@]}" || return 1
    BOX=$CHEST py "$M" look "$P/crops-chest-console-f8-f24-f120.jpg" 8,24,120 "$PIC" "console s44=$CB/ttc-s44.mp4" \
        "console s42=$CB/ttc-s42.mp4" "console s43=$CB/ttc-s43.mp4" || return 1
    local f a b c
    for f in 8 21; do   # head window, three tiles a sheet (1920 wide), so a strand is still a strand when the sheet is read
        a=("console-lightx2v=$CB/ttc-s44.mp4"); c=$(has cpu-card) && a+=("$c")
        py "$M" look "$P/look-head-f$f-console-cpu.jpg" "$f" "$PIC" "${a[@]}" || return 1
        b=(); c=$(has cpu-card) && b+=("$c"); c=$(has dev-card-alloff) && b+=("$c")
        py "$M" look "$P/look-head-f$f-cpu-alloff.jpg" "$f" "$PIC" "${b[@]}" || return 1
        b=(); c=$(has dev-card-served) && b+=("$c"); c=$(has dev-stream4) && b+=("$c")
        py "$M" look "$P/look-head-f$f-served-stream4.jpg" "$f" "$PIC" "${b[@]}" || return 1
    done
}
pulse_rows() {
    local cal=() s
    for s in 42 43 44; do
        [ -s "$C1360/v1t-ex4fl-10-f8-2p-s$s.yuv" ] && cal+=("t1360 v1t-ex4fl-10-f8-2p-s$s lossless=$C1360/v1t-ex4fl-10-f8-2p-s$s.yuv")
        cal+=("console-lightx2v s$s mp4=$CB/ttc-s$s.mp4")
    done
    rm -f "$P/pulse.jsonl.tmp"
    py "$T/pulse1342.py" "$P/pulse.jsonl.tmp" "${pulse[@]}" "${cal[@]}" > /dev/null || return 1
    mv "$P/pulse.jsonl.tmp" "$P/pulse.jsonl"
    py "$T/pulse1342.py" table "$P/pulse.jsonl" > "$P/table-pulse.txt.tmp" && mv "$P/table-pulse.txt.tmp" "$P/table-pulse.txt"
}
latents() {
    py "$T/latcmp1342.py" "$REF" "$D/out" > "$P/p2-compare.txt.tmp" && mv "$P/p2-compare.txt.tmp" "$P/p2-compare.txt"
}
step "chest rows" chest_rows
step "console rows" console_rows
step "sheets" sheets
step "pulse rows" pulse_rows
step "latents" latents
echo "extras1342: ${#looks[@]} clips, $bad steps failed, $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit "$bad"
