#!/bin/bash
# Task 1998: the mechanical end, once the CPU rescore (detached job t1998-cpu2) has ended.
#   finish1998.sh [RESULT_JSON]
# Reruns the two writers (INDEX.txt of the pair folders, the ROWS text) so they carry the CPU lines, copies ROWS to
# the pair folder and to the task folder, prints the CPU lines and, with RESULT_JSON, writes the hand-off there
# (handoff1998.py; status done when the 15 CPU rows are in, else waiting). Safe to rerun. It commits the task
# folder's ROWS file with tp-commit when the rerun changed it.
set -u
R=/home/smarton/fasth3/tt-metal
PY=$R/python_env/bin/python
D=/home/smarton/fasth3/data/t1998
P=/home/smarton/fasth3/private/web-default-beyond-list
n=$(grep -l "VB {" "$D"/score/cpu-*.log 2>/dev/null | wc -l)
echo "CPU rows in: $n of 15"
"$PY" "$R/tt-project/t1998/index1998.py" || exit 1
"$PY" "$R/tt-project/t1998/rows1998.py" > "$D/read/rows-short.txt" || exit 1
cut -c1-400 "$D/read/rows-short.txt"
cp "$D/read/ROWS-beyond-list.md" "$P/ROWS.txt" || exit 1
cp "$D/read/ROWS-beyond-list.md" "$R/tt-project/t1998/ROWS-beyond-list.md" || exit 1
grep -h "^CPU " "$D/read/ROWS-beyond-list.md" > "$D/read/cpu-lines.txt"
cat "$D/read/cpu-lines.txt"
if ! git -C "$R" diff --quiet -- tt-project/t1998/ROWS-beyond-list.md; then
    "$R/tt-project/harness/bin/tp-commit" $'tt-project: t1998 ROWS with the CPU rescore\n\nCo-Authored-By: Claude <noreply@anthropic.com>' tt-project/t1998/ROWS-beyond-list.md || exit 1
fi
if [ $# -ge 1 ]; then
    "$PY" "$R/tt-project/t1998/handoff1998.py" --out "$1" || exit 1
fi
