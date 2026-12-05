#!/usr/bin/env bash
# Task 1332 (NO2P branch): no new clip is rendered. Re-read task 1315's old Eros exports and the chat's Console and
# old Eros stream clips with the chat's perframe.py as it stands now, whole frame (MARGIN=0), into pf0/ of this task's
# result folder. The 16-pixel-border rows (MARGIN=16) are task 1333's pf16/ rows of the same tool; three of them are
# read again here into pf16-check/ to show they are the same state. Resumes: a clip with a row is skipped.
# CPU work through harness/bin/fasth3-cpu (one process at a time, nice 19, CPUs 16-23). No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-olderos
C=/home/smarton/fasth3/private/blur-4step/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
export TZ=America/Los_Angeles
mkdir -p "$R/pf0" "$R/pf16-check" "$R/log"
say() { echo "reread1332 $(date '+%H:%M:%S PST'): $*"; }
one() { # <folder> <margin> <clip>
    local out="$R/$1/$(basename "$3" .mp4).txt"
    [ -s "$out" ] && return 0
    [ -f "$3" ] || { say "missing $3"; return 0; }
    if MARGIN=$2 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$3" > "$out.tmp" 2>> "$R/log/$1.err"; then mv "$out.tmp" "$out"; else
        say "perframe failed on $3"; rm -f "$out.tmp"
    fi
}
say "tool sha256 $(sha256sum "$CHAT/perframe.py" | cut -c1-64)"
for s in 44 42 43; do
    for a in sv p31 p30 p28 e8; do one pf0 0 "$C/q7a-ex4fl-10-$a-s$s.mp4"; done
    for a in sv p30 e8; do one pf0 0 "$C/q7ah-ex4fl-10-$a-s$s.mp4"; done
    one pf0 0 "$B1/ttc-s$s.mp4"
    one pf0 0 "$B1/soe-s$s.mp4"
done
say "raw whole-frame rows done: $(ls "$R/pf0" | grep -c 'txt$')"
one pf16-check 16 "$C/q7a-ex4fl-10-sv-s44.mp4"
one pf16-check 16 "$C/q7ah-ex4fl-10-p30-s42.mp4"
one pf16-check 16 "$B1/ttc-s43.mp4"
say "check rows done"
for s in 44 42 43; do
    for a in sv p31 p30 p28 e8; do one pf0 0 "$C/q7a-ex4fl-10-$a-s$s.sharp.mp4"; done
    for a in sv p30 e8; do one pf0 0 "$C/q7ah-ex4fl-10-$a-s$s.sharp.mp4"; done
done
say "tool sha256 at the end $(sha256sum "$CHAT/perframe.py" | cut -c1-64)"
say "all done: $(ls "$R/pf0" | grep -c 'txt$') whole-frame rows"
