#!/usr/bin/env bash
# Task 1332: CPU post step of this task's old Eros arms (g31, g30, p3031 under q7a; p31 under q7ah).
#   post1332.sh pass   one pass over the clips that exist now: exports (raw + sharpen), fur-window and whole-frame rows,
#                      head rows, hair/edge/flicker rows, pairs against the served clip, sheets, table
#   post1332.sh loop   a pass whenever a new clip is complete, until both device chains have ended; then a last pass
#                      and log/post.done
# Writes only under this task's result folder (machine change #7375). Task 1315's folder is read only (served clips).
# Every step skips what is done, so a rerun resumes. CPU work through harness/bin/fasth3-cpu (one process at a time,
# 4 threads, nice 19, CPUs 16-23). No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1332
R=/home/smarton/fasth3/private/blur-olderos
B=/home/smarton/fasth3/private/blur-4step
O=/home/smarton/fasth3/data/t1332/out
F=/home/smarton/fasth3/data/t1332/frames
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
B1=/home/smarton/chat-run/cb/b1
SEEDS="44 42 43"
export TZ=America/Los_Angeles
mkdir -p "$R/clips" "$R/pairs" "$R/log" "$R/crops" "$R/first"
say() { echo "post1332 $(date '+%H:%M:%S PST'): $*"; }

names() { # clips of a label whose frames, sound and record are all on disk (the record is written last)
    local j b
    for j in "$O/$1"/*-s4[234].json; do
        [ -f "$j" ] || continue
        b=${j%.json}
        [ -f "$b.yuv" ] && [ -f "$b.aud.npy" ] && basename "$b"
    done
}
count() { { names q7a; names q7ah; } | grep -c . || true; }

pass() {
    local l n s a c raw=() tiles
    # 1. exports: raw and with serving's sharpen, from the same lossless frames
    for l in q7a q7ah; do
        mapfile -t n < <(names "$l")
        [ ${#n[@]} -gt 0 ] || continue
        "$CPU" "$PY" -I "$D/measure1332.py" export "$O/$l" "$R" --sharp "${n[@]}" >> "$R/log/export.log" 2>&1 || say "export failed for $l (log/export.log)"
        for c in "${n[@]}"; do [ -f "$R/clips/$c.mp4" ] && raw+=("$R/clips/$c.mp4"); done
    done
    say "exports: ${#raw[@]} raw clips of this task"
    # 2. the chat's perframe.py: the fur window (the pass line) and the whole frame (the second view)
    bash "$D/fur1332.sh" >> "$R/log/fur.log" 2>&1
    BOX= OUT=pf16 bash "$D/fur1332.sh" >> "$R/log/pf16.log" 2>&1
    if [ ${#raw[@]} -gt 0 ]; then
        # 3. head rows (shift of the head window at frames 1-8) and 4. hair/edge, luma, still-pixel flicker, last frame
        "$CPU" "$PY" -I "$D/head1332.py" "$R/head.jsonl" "${raw[@]}" >> "$R/log/head.log" 2>> "$R/log/head.err" || say "head rows failed"
        "$CPU" "$PY" -I "$D/measure1332.py" rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${raw[@]}" >> "$R/log/rows.log" 2>&1 || say "rows failed (log/rows.log)"
        # 5. each arm beside the served clip of the same seed (task 1315's raw export; same noise)
        for c in "${raw[@]}"; do
            n=$(basename "$c" .mp4); s=${n##*-s}
            grep -q "\"label\": \"$n\"" "$R/pairs.jsonl" 2> /dev/null && continue
            "$CPU" "$PY" -I "$D/measure1332.py" pair "$R" "$n" "$B/clips/q7a-ex4fl-10-sv-s$s.mp4" "$c" >> "$R/log/pair.log" 2>&1 || say "pair failed for $n"
        done
    fi
    # 6. sheets: the fur window at 2x at frames 8, 24, 120 (Console first), and frames 0-11 with served on top
    for s in $SEEDS; do
        tiles=("Console=$B1/ttc-s$s.mp4" "served=$B/clips/q7a-ex4fl-10-sv-s$s.mp4")
        for a in g31 g30 p3031; do [ -f "$R/clips/q7a-ex4fl-10-$a-s$s.mp4" ] && tiles+=("$a=$R/clips/q7a-ex4fl-10-$a-s$s.mp4"); done
        [ -f "$R/clips/q7ah-ex4fl-10-p31-s$s.mp4" ] && tiles+=("h-p31=$R/clips/q7ah-ex4fl-10-p31-s$s.mp4")
        if [ ${#tiles[@]} -gt 2 ] && [ "$(cat "$R/crops/fur-new-s$s.n" 2> /dev/null)" != "${#tiles[@]}" ]; then
            "$CPU" "$PY" -I "$D/sheet1332.py" fur "$R/crops/fur-new-s$s" "${tiles[@]}" >> "$R/log/sheet.log" 2>&1 && echo "${#tiles[@]}" > "$R/crops/fur-new-s$s.n"
        fi
        # the arms task 1315 rendered, for the per-arm crop sheet of the rule: two sheets a seed
        [ -f "$R/crops/fur-old-s$s-f120.jpg" ] || "$CPU" "$PY" -I "$D/sheet1332.py" fur "$R/crops/fur-old-s$s" "Console=$B1/ttc-s$s.mp4" \
            "served=$B/clips/q7a-ex4fl-10-sv-s$s.mp4" "p31=$B/clips/q7a-ex4fl-10-p31-s$s.mp4" "p30=$B/clips/q7a-ex4fl-10-p30-s$s.mp4" \
            "p28=$B/clips/q7a-ex4fl-10-p28-s$s.mp4" "e8=$B/clips/q7a-ex4fl-10-e8-s$s.mp4" >> "$R/log/sheet.log" 2>&1
        [ -f "$R/crops/fur-hifi-s$s-f120.jpg" ] || "$CPU" "$PY" -I "$D/sheet1332.py" fur "$R/crops/fur-hifi-s$s" "Console=$B1/ttc-s$s.mp4" \
            "h-sv=$B/clips/q7ah-ex4fl-10-sv-s$s.mp4" "h-p30=$B/clips/q7ah-ex4fl-10-p30-s$s.mp4" "h-e8=$B/clips/q7ah-ex4fl-10-e8-s$s.mp4" \
            "served sharpened=$B/clips/q7a-ex4fl-10-sv-s$s.sharp.mp4" "e8 sharpened=$B/clips/q7a-ex4fl-10-e8-s$s.sharp.mp4" >> "$R/log/sheet.log" 2>&1
        for a in q7a-ex4fl-10-g31 q7a-ex4fl-10-g30 q7a-ex4fl-10-p3031 q7ah-ex4fl-10-p31; do
            [ -f "$R/clips/$a-s$s.mp4" ] && [ ! -f "$R/first/first-s$s-$a.jpg" ] || continue
            "$CPU" "$PY" -I "$D/sheet1332.py" first "$R/first/first-s$s-$a.jpg" "$B/clips/q7a-ex4fl-10-sv-s$s.mp4" "$R/clips/$a-s$s.mp4" >> "$R/log/sheet.log" 2>&1
        done
    done
    # 7. the tables: the fur view (judged) and the whole-frame view
    "$CPU" "$PY" -I "$D/furtable1332.py" > "$R/log/furtable.log" 2>&1 || say "fur table failed (log/furtable.log)"
    say "pass done: $(count) clips on disk, $(ls "$R/fur" | grep -c 'txt$') fur rows, $(ls "$R/pf16" | grep -c 'txt$') whole-frame rows"
}

case ${1:-pass} in
    pass) pass ;;
    loop)
        rm -f "$R/log/post.done"
        seen=-1
        while :; do
            ended=0
            [ -e "$D/c1332q7a.done" ] && [ -e "$D/c1332q7ah.done" ] && ended=1
            now=$(count)
            if [ "$now" != "$seen" ] || [ $ended = 1 ]; then seen=$now; pass; fi
            [ $ended = 1 ] && break
            sleep 60
        done
        say "chains ended: q7a rc $(cat "$D/c1332q7a.done") q7ah rc $(cat "$D/c1332q7ah.done"); $(count) clips"
        date '+%H:%M:%S PST' > "$R/log/post.done"
        ;;
    *) echo "usage: post1332.sh pass | loop" >&2; exit 2 ;;
esac
