#!/bin/bash
# t1419 watcher, detached and model-free. It waits for the post step in progress, then
#   stage 1: the 4 s clips of main and of Parshwa's branch exist (or their chains ended)
#   stage 2: chains lx, m, p and b ended
# and at each stage runs post1419.sh, writes the tables and posts the measured rows as a ROWS note
# (marked as numbers before the look at crops and diff videos). Marker files: post/stage1.done, post/stage2.done.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1419; R=$D/post
RUN=$T/state/runs/5118; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; TTP=$T/harness/bin/ttp
have4() {  # have4 <folder> <prefix>: the three 4 s clips with their records
    local s; for s in 44 42 43; do
        [ -s "$D/out/$1/$2-hf-ex4s-n107-f8-a-s$s.json" ] && [ -s "$D/out/$1/frames/$2-hf-ex4s-n107-f8-a-s$s.yuv" ] || return 1
    done
}
ended() { [ -e "$RUN/chain-$1.rc" ]; }
stage1() { { have4 mhf main || ended m; } && { have4 phf pshah || ended p; }; }
stage2() { ended lx && ended m && ended p && ended b; }
rows() {  # rows <stage> <shape> <title>
    local f=$R/table-stage$1-$2.txt
    "$PY" -I "$T/t1419/table1419.py" "$2" > "$f" 2>&1
    {
        echo "ROWS hyperflow-trees $3, stage $1, posted by the job's own script: numbers as measured, crops and diff videos not yet looked at, so no line is final. Hedgehog ex4 start picture, still camera, 1344x768, 8 forwards, seeds 44/42/43, rendered on blx04 12-06/12-07 PST, export raw x264 veryfast crf 17 from lossless frames."
        "$PY" -I "$T/t1419/table1419.py" "$2" --note 2>&1
        echo "Clips with the diff video underneath: $R/clips/<arm>-...-page.mp4 (main-hf, pshah-hf, hfs = as served, hfo = speed defaults off); crops $R/crops/fur-$2-s4x.jpg; whole table $f"
    } > "$R/note-stage$1-$2.txt"
    "$TTP" note "$(cut -c1-1900 "$R/note-stage$1-$2.txt" | head -c 3800)" > /dev/null 2>&1
}
while [ ! -e "$RUN/post1.rc" ]; do sleep 30; done
for st in 1 2; do
    [ -e "$R/stage$st.done" ] && continue
    while ! stage$st; do sleep 60; done
    sleep 60    # a record just written: let its clip finish on disk
    bash "$T/t1419/post1419.sh" > "$R/log/post-stage$st.out" 2>&1
    rows $st n107 "4 s (107 frames)"
    rows $st n243 "10 s (243 frames)"
    "$TTP" progress report result --key "stage$st" "post step and tables of stage $st: $R/table-stage$st-n107.txt $R/table-stage$st-n243.txt" > /dev/null 2>&1
    date > "$R/stage$st.done"
done
