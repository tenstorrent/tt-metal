#!/bin/bash
# Task 1361: extra playable pairs for the answer (CPU only, one encode at a time through fasth3-cpu).
#  stack-*  : served Mystic 8+3 (task 1334's clip, same start noise, seed 44) beside the ErosMax-full + Mystic 0.25
#             stack clips of task 1197 (the next lever; one seed, not a candidate).
#  chili-*  : serving's Mystic clip of 12-05 beside Chili's clip of the same picture and seed (NOT the same noise).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
P=/home/smarton/fasth3/private/bg-kept/pairs
A=/home/smarton/fasth3/private/bg-kept/add1/clips
C=/home/smarton/fasth3/private/lightx2v-10eros/clips
D3=/home/smarton/chat-run/drift3
pair() {  # OUT LEFT_TITLE LEFT RIGHT_TITLE RIGHT NOTE
    local o=$P/$1.mp4
    [ -s "$o" ] && { echo "have $1"; return 0; }
    [ -s "$3" ] && [ -s "$5" ] || { echo "missing input for $1"; return 0; }
    if "$CPU" "$PY" -I "$T/t1361/pairs1361.py" video "$o.tmp.mp4" "$2" "$3" "$4" "$5" </dev/null; then
        mv "$o.tmp.mp4" "$o"
        printf '%s.mp4  left %s (%s)  right %s (%s)  %s\n' "$1" "$3" "$2" "$5" "$4" "$6" >> "$P/PAIRS.txt"
        echo "made $1"
    else
        rm -f "$o.tmp.mp4"; echo "FAILED $1"
    fi
}
pair stack-erosmaxFull-mystic025-hyperflow8-s44 "served Mystic 8+3" "$A/v1tm025-ex4s-10-f8-2p-s44.mp4" \
    "ErosMax full + Mystic 0.25 + HyperFlow 8" "$C/v1nm025hf-ex4s-10-f8-d-s44.mp4" \
    "same start noise; right rendered 2026-12-03 10:34 PST on blx04, job 470, tree b6a097564b9a, task 1197; right clip's own export is crf 17 mbtree=1"
pair stack-erosmaxFull-mystic025-lightx2v4-s44 "served Mystic 8+3" "$A/v1tm025-ex4s-10-f8-2p-s44.mp4" \
    "ErosMax full + Mystic 0.25 + LightX2V 4" "$C/v1nm025lx-ex4s-10-f4-d-s44.mp4" \
    "same start noise; right rendered 2026-12-03 on blx04, job 450, tree b6a097564b9a, task 1197; right clip's own export is crf 17 mbtree=1"
for s in 42 43 44; do
    pair chili-vs-servedMystic8-s$s "serving Mystic 8, 12-05" "$D3/mystic8-ex4-$s.mp4" "Chili, 12-05" "$D3/chili-ex4-$s.mp4" \
        "NOT the same noise: two services, same picture and seed number; both are front-door clips with each service's own export"
done
echo "extra pairs done"
