#!/bin/bash
# t1003: the CPU post-processing after the device jobs, one process at a time through fasth3-cpu (cores 16-23):
# background rows, look strips, first pass and clip matches; image cells first (the landing waits on them), then text.
set -u
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1003; cd "$R" || exit 1
PY="tt-project/harness/bin/fasth3-cpu python_env/bin/python"
P="$PY -I tt-project/t1003/post1003.py"
mkdir -p "$D/bg" "$D/strips"
for g in image text; do
    $P pairs $g "$D/bg/pairs-$g.txt"
    $PY tt-project/t990/bgstab.py --pairs "$D/bg/pairs-$g.txt" --out "$D/bg/rows.jsonl" --viz "$D/bg/viz"
    python3 tt-project/t916/bg916.py "$D/bg/rows.jsonl" > "$D/bg/table.txt.tmp" && mv "$D/bg/table.txt.tmp" "$D/bg/table.txt"
    $P strips "$D/strips" $g
    date > "$D/post-$g.done"
    if [ $g = image ]; then
        $P match > "$D/match.txt" 2>&1
        $P first "$D/first.json"
        date > "$D/post-first.done"
    fi
done
