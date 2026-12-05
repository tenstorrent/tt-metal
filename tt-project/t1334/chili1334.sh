#!/bin/bash
# t1334 Chili read (Update of 07:20 PST): the chat's tools on the Chili clips and on the chat's own
# Mystic web clips (my-s4x), read only, outputs under blur-mystic/chili. Rule: RULE-MYSTIC-ADD-2.txt.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
B1=$CHAT/cb/b1
PIC=$CHAT/chili/ex4-first.jpg
R=/home/smarton/fasth3/private/blur-mystic
O=$R/chili
BOX=100,330,320,240
mkdir -p "$O"/pf-fur "$O"/pf-m16 "$O"/pf-m0 "$O"/first "$O"/bd

tool() {  # folder, "ENV=..." words, tool, clip
    local o pic="$PIC"
    o="$O/$1/$(basename "$4" .mp4).txt"
    [ -s "$o" ] && return 0
    [ -s "$4" ] || { echo "missing $4" >> "$O/log.txt"; return 0; }
    [ "$3" = first.py ] && pic=""
    # shellcheck disable=SC2086
    if env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$O/log.txt"; then mv "$o.tmp" "$o"; else echo "$3 ($2) on $(basename "$4") failed" >> "$O/log.txt"; rm -f "$o.tmp"; fi
}

for c in "$B1"/chili-s44.mp4 "$B1"/chili-s42.mp4 "$B1"/chili-s43.mp4 "$B1"/my-s44.mp4 "$B1"/my-s42.mp4 "$B1"/my-s43.mp4 "$CHAT"/chili/old-chili-ex4.mp4; do
    tool pf-fur "BOX=$BOX MARGIN=16" perframe.py "$c"
    tool pf-m16 "MARGIN=16" perframe.py "$c"
    tool pf-m0 "MARGIN=0" perframe.py "$c"
    tool first "T1334=1" first.py "$c"
    tool bd "MARGIN=16" bands.py "$c"
done
date -u +%FT%TZ > "$O/tools.done"
