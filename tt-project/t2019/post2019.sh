#!/bin/bash
# Task 2019: read an arm's clips against arm A of job j1 and judge them by RULE.md.
#   post2019.sh [--first] <arm> [<arm> ...]        arms: B (job j1), C, C2 (job j2)
# --first: only the first stage (still-pixel flicker on the common mask, background swim) and its table.
# Steps, each one process through fasth3-cpu (one at a time, 4 CPUs), in t1994/after-fw1994.sh's order:
#   pairs -> flicker (common mask) -> background -> [first table] -> per-frame flicker terms -> picture and sound rows
#   -> stereo rows -> table and verdict -> look videos, stills, sheets -> 2x crops -> table again
# Writes $D/read/<arm>/ (rows of each step), $D/read/FIRST-<arm>.txt, TABLE-<arm>.txt, rows-<arm>.json and the look
# material under $LOOK/<arm>/. A step whose output is complete is skipped; FORCE=1 redoes every step.
# VBENCH="file ..." gives the VBench rows (default: $D/read/vbench* and $D/score/*.log); without them: pending.
# No scoring, no device job, no other host: everything runs here on the pulled clips.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
D=${T2019_DATA:-/home/smarton/fasth3/data/t2019}
LOOK=${T2019_LOOK:-/home/smarton/fasth3/private/t2019-hyperflow-matmul}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
# 4 of fasth3-cpu's CPUs, so that ffmpeg and OpenCV, which size their thread pools by the CPUs they see, stay at 4
cpu() { FASTH3_CPU_LIST=16-19 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu "$@"; }
FIRST=0; [ "${1:-}" = "--first" ] && { FIRST=1; shift; }
[ $# -ge 1 ] || { sed -n '2,12p' "$0"; exit 2; }
cd "$HERE" || exit 1
for arm in "$@"; do
    R=$D/read/$arm; P=$R/pairs-A-$arm.tsv
    mkdir -p "$R" "$LOOK"
    [ "${FORCE:-0}" = 1 ] && rm -f "$R"/flk-$arm.jsonl "$R"/bg-$arm.jsonl "$R"/rows-$arm.jsonl "$R"/snd-$arm.jsonl "$R"/flkframes/*.json
    $PY pairs2019.py "$arm" || { echo "post2019 $arm: no pair yet"; continue; }
    # first stage
    if ! $PY lay2019.py done "$arm" "$R/flk-$arm.jsonl"; then
        cpu $PY flk2019.py "$P" "$R/mask" > "$R/flk-$arm.jsonl.part" && mv "$R/flk-$arm.jsonl.part" "$R/flk-$arm.jsonl" \
            || { echo "post2019 $arm: flicker read failed"; continue; }
    fi
    $PY lay2019.py done "$arm" "$R/bg-$arm.jsonl" || cpu $PY bg2019.py "$arm" || { echo "post2019 $arm: background read failed"; continue; }
    $PY judge2019.py "$arm" --first
    [ $FIRST = 1 ] && continue
    # the other rows
    mkdir -p "$R/flkframes"
    $PY lay2019.py pairs "$arm" | while IFS=$'\t' read -r left right tag; do
        [ -s "$R/flkframes/$tag.json" ] || cpu $PY flkframes2019.py "$left" "$right" "$R/flkframes/$tag.json" > /dev/null < /dev/null
    done
    rate=$($PY lay2019.py rate "$arm")
    if ! $PY lay2019.py done "$arm" "$R/rows-$arm.jsonl"; then
        cpu $PY pic2019.py measure --label "$arm" --names A "$arm" --out "$R" --bgpy $PY --pairs-file "$P" \
            --bg-rows "$R/bg-$arm.jsonl" --rate "$rate" || { echo "post2019 $arm: picture read failed"; continue; }
    fi
    $PY lay2019.py done "$arm" "$R/snd-$arm.jsonl" || cpu $PY snd2019.py "$arm" "$rate"
    # shellcheck disable=SC2086
    $PY judge2019.py "$arm" ${VBENCH:+--vbench $VBENCH} > /dev/null
    # look material
    cpu $PY sheet2019.py "$arm" $([ "${FORCE:-0}" = 1 ] && echo --force)
    cpu $PY crop2019.py "$P" "$LOOK/$arm" "A as served" "$arm" --rows "$R/rows-$arm.jsonl"
    # shellcheck disable=SC2086
    $PY judge2019.py "$arm" ${VBENCH:+--vbench $VBENCH}
    echo "post2019 $arm: $D/read/TABLE-$arm.txt $D/read/rows-$arm.json $LOOK/$arm/"
done
