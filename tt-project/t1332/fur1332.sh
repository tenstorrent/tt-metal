#!/usr/bin/env bash
# Task 1332, the 06:30 PST order (message id 3206): the fur-window rows of RULE-OLDEROS-FUR.txt. The chat's perframe.py
# with BOX=100,330,320,240 on task 1315's old Eros exports (raw and sharpened), Console's clips and the chat's old Eros
# and ErosMax stream clips, into fur/ of this task's result folder. No clip is rendered. Resumes: a clip with a row is
# skipped. CPU work through harness/bin/fasth3-cpu (one process at a time, nice 19, CPUs 16-23). No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-olderos
C=/home/smarton/fasth3/private/blur-4step/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
BOX=${BOX-100,330,320,240}  # BOX= (empty) gives the whole-frame rows (the second view): OUT=pf16
OUT=${OUT:-fur}
export TZ=America/Los_Angeles
mkdir -p "$R/$OUT" "$R/log"
say() { echo "fur1332 $(date '+%H:%M:%S PST'): $*"; }
one() { # <clip>
    local out="$R/$OUT/$(basename "$1" .mp4).txt"
    [ -s "$out" ] && return 0
    [ -f "$1" ] || { say "missing $1"; return 0; }
    if BOX=$BOX MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$1" > "$out.tmp" 2>> "$R/log/$OUT.err"; then mv "$out.tmp" "$out"; else
        say "perframe failed on $1"; rm -f "$out.tmp"
    fi
}
say "tool sha256 $(sha256sum "$CHAT/perframe.py" | cut -c1-64) BOX=$BOX MARGIN=16"
for s in 44 42 43; do
    one "$B1/ttc-s$s.mp4"; one "$B1/soe-s$s.mp4"; one "$B1/sem-s$s.mp4"
    for x in "" .sharp; do
        for a in sv p31 p30 p28 e8; do one "$C/q7a-ex4fl-10-$a-s$s$x.mp4"; done
        for a in sv p30 e8; do one "$C/q7ah-ex4fl-10-$a-s$s$x.mp4"; done
        # this task's own arms (coordinator update 06:35 PST): exports under this task's result folder
        for a in g31 g30 p3031; do [ -f "$R/clips/q7a-ex4fl-10-$a-s$s$x.mp4" ] && one "$R/clips/q7a-ex4fl-10-$a-s$s$x.mp4"; done
        [ -f "$R/clips/q7ah-ex4fl-10-p31-s$s$x.mp4" ] && one "$R/clips/q7ah-ex4fl-10-p31-s$s$x.mp4"
    done
done
say "tool sha256 at the end $(sha256sum "$CHAT/perframe.py" | cut -c1-64)"
say "all done: $(ls "$R/$OUT" | grep -c 'txt$') rows in $OUT"
