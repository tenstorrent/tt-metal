#!/usr/bin/env bash
# Task 1339: read task 1315's exports with the chat's perframe.py on the fur window (the blur rule of 06:25 PST 12-05,
# LINE-0625.txt): BOX=100,330,320,240, MARGIN=16. One row file per clip in pffur/. Resumes: a clip with a row is
# skipped. CPU work through harness/bin/fasth3-cpu. Old Eros raw first.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-4step
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
export TZ=America/Los_Angeles MARGIN=16 BOX=100,330,320,240
mkdir -p "$R/pffur" "$R/log"
say() { echo "rereadfur $(date '+%H:%M:%S PST'): $*"; }
one() {
    local out="$R/pffur/$(basename "$1" .mp4).txt"
    [ -s "$out" ] && return 0
    [ -f "$1" ] || { say "missing $1"; return 0; }
    if "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$1" > "$out.tmp" 2>> "$R/log/pffur.err"; then mv "$out.tmp" "$out"; else
        say "perframe failed on $1"; rm -f "$out.tmp"
    fi
}
say "tool sha256 $(sha256sum "$CHAT/perframe.py" | cut -c1-64) BOX=$BOX MARGIN=$MARGIN"
for s in 44 42 43; do one "$B1/ttc-s$s.mp4"; done
for s in 44 42 43; do for a in sv p31 p30 p28 e8; do one "$R/clips/q7a-ex4fl-10-$a-s$s.mp4"; done; done
for s in 44 42 43; do for a in sv p30 e8; do one "$R/clips/q7ah-ex4fl-10-$a-s$s.mp4"; done; done
say "old Eros raw done"
for s in 44 42 43; do for a in sv p31 p30 p28 e8; do one "$R/clips/q7a-ex4fl-10-$a-s$s.sharp.mp4"; done; done
for s in 44 42 43; do for a in sv p30 e8; do one "$R/clips/q7ah-ex4fl-10-$a-s$s.sharp.mp4"; done; done
say "old Eros sharpen done"
for c in "$R"/clips/v1t-*-s4[234].mp4 "$R"/clips/v1tm-*-s4[234].mp4; do one "$c"; done
say "ErosMax raw done"
for c in "$R"/clips/*.sharp.mp4; do one "$c"; done
for s in 44 42 43; do for b in soe oe4 oe sem em4 em my hf lx; do one "$B1/$b-s$s.mp4"; done; done
say "all done: $(ls "$R/pffur" | grep -c 'txt$') rows"
