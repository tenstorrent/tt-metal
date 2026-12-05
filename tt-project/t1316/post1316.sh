#!/bin/bash
# post1316.sh <label>: CPU steps for one label's clips of task 1316 (run detached; every step skips what is done).
#   exports (raw; the one-pass arms also with serving's sharpen), the rule's rows, the pairs against the served clip of
#   the same seed (first pass, pair and difference videos), the chat's perframe.py and the background rows.
set -u
L=$1
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1316
O=/home/smarton/fasth3/data/t1316/out/$L
R=/home/smarton/fasth3/private/stream-cuts
F=/home/smarton/fasth3/data/t1316/frames
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
BASE=srv-ex4fl-10-f4-eu
mkdir -p "$R/clips" "$R/bg" "$R/log"
two=(); one=()
for y in "$O/$L"-ex4fl-10-*.yuv; do
    [ -f "$y" ] || continue
    n=$(basename "$y" .yuv)
    [ -f "$O/$n.json" ] && [ -f "$O/$n.aud.npy" ] || { echo "post: $n has no record or sound, left out"; continue; }
    case $n in *-2p-*) two+=("$n") ;; *) one+=("$n") ;; esac
done
echo "post: $L two-pass ${#two[@]} one-pass ${#one[@]}"
[ ${#two[@]} -gt 0 ] && { "$CPU" "$PY" -I "$D/measure1316.py" export "$O" "$R" "${two[@]}" || exit 3; }
[ ${#one[@]} -gt 0 ] && { "$CPU" "$PY" -I "$D/measure1316.py" export "$O" "$R" --sharp "${one[@]}" || exit 3; }
all=("${two[@]}" "${one[@]}")
[ ${#all[@]} -gt 0 ] || { echo "post: no clips for $L"; exit 4; }
clips=()
for n in "${all[@]}"; do clips+=("$R/clips/$n.mp4"); done
for n in "${one[@]}"; do clips+=("$R/clips/$n.sharp.mp4"); done
"$CPU" "$PY" -I "$D/measure1316.py" rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${clips[@]}" || exit 5
: > "$R/bg/pairs-$L.txt.tmp"
for n in "${all[@]}"; do
    s=${n##*-s}
    s=${s%%-*}
    b=$R/clips/$BASE-s$s.mp4
    [ "$n" = "$BASE-s$s" ] && continue
    [ -f "$b" ] || { echo "post: no served clip for seed $s, $n has no pair"; continue; }
    "$CPU" "$PY" -I "$D/measure1316.py" pair "$R" "$n" "$b" "$R/clips/$n.mp4" || exit 6
    echo "$n $b $R/clips/$n.mp4" >> "$R/bg/pairs-$L.txt.tmp"
done
mv "$R/bg/pairs-$L.txt.tmp" "$R/bg/pairs-$L.txt"
"$CPU" "$PY" -I /home/smarton/chat-run/perframe.py /home/smarton/chat-run/chili/ex4-first.jpg "${clips[@]}" \
    > "$R/log/perframe-$L.txt.tmp" 2> "$R/log/perframe-$L.err" && mv "$R/log/perframe-$L.txt.tmp" "$R/perframe-$L.txt"
echo "post: perframe rc $?"
[ -s "$R/bg/pairs-$L.txt" ] && { "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs-$L.txt" --out "$R/bg/rows.jsonl" \
    --viz "$R/bg/viz" --cell "$L" > "$R/log/bgstab-$L.log" 2>&1; echo "post: bgstab rc $?"; }
echo "post: $L done"
