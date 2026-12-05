#!/usr/bin/env bash
# Task 1333: re-read task 1315's exports with the chat's perframe.py at MARGIN=16 (the blur line of 05:40 PST 12-05
# leaves a 16-pixel border out). Rows of task 1315's table read before 05:09 PST are whole frame; this writes the
# margin rows per clip to pf16/. Resumes: a clip with a row is skipped. CPU work through harness/bin/fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-4step
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
export TZ=America/Los_Angeles MARGIN=16
mkdir -p "$R/pf16"
say() { echo "reread16 $(date '+%H:%M:%S PST'): $*"; }
one() {
    local out="$R/pf16/$(basename "$1" .mp4).txt"
    [ -s "$out" ] && return 0
    [ -f "$1" ] || { say "missing $1"; return 0; }
    if "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$1" > "$out.tmp" 2>> "$R/log/pf16.err"; then mv "$out.tmp" "$out"; else
        say "perframe failed on $1"; rm -f "$out.tmp"
    fi
}
say "tool sha256 $(sha256sum "$CHAT/perframe.py" | cut -c1-64)"
for s in 44 42 43; do for a in sv p31 e8 p30 p28; do one "$R/clips/q7a-ex4fl-10-$a-s$s.mp4"; done; done
say "old Eros raw done"
for s in 44 42 43; do one "$B1/ttc-s$s.mp4"; done
for s in 44 42 43; do for a in sv p31 e8 p30 p28; do one "$R/clips/q7a-ex4fl-10-$a-s$s.sharp.mp4"; done; done
say "old Eros sharpen done"
for c in "$R"/clips/q7ah-*-s4[234].mp4; do one "$c"; done
say "old Eros hifi raw done"
for c in "$R"/clips/v1t-*-s4[234].mp4 "$R"/clips/v1tm-*-s4[234].mp4; do one "$c"; done
say "ErosMax raw done"
for s in 44 42 43; do for b in soe oe4 sem em4 em; do one "$B1/$b-s$s.mp4"; done; done
for c in "$R"/clips/*.sharp.mp4; do one "$c"; done
say "all done: $(ls "$R/pf16" | grep -c 'txt$') rows"
