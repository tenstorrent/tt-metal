#!/bin/bash
# Task 1333: write REJUDGE.txt (task 1315's blur arms re-judged on the blur line of 05:40 PST 12-05)
# from the MARGIN=16 re-read rows (pf16/), TABLE-BLUR.txt's device seconds and the VBench logs.
# Reads only; the one file it writes is REJUDGE.txt (via a temp file beside it).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-4step
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
export TZ=America/Los_Angeles
out="$R/REJUDGE.txt.tmp.$$"
{
    cat <<EOF
REJUDGE.txt: task 1315's blur arms re-judged on the blur line of 05:40 PST 2026-12-05 (task 1333, written $(date '+%H:%M %Z %Y-%m-%d'))

The line (set by the chat agent about 05:25 PST 12-05, chat c3897f6 message id 3201; adopted by the coordinator at 05:40 PST):
TT Console LightX2V's own row with a 16-pixel border left out, 1.25 / 1.37 / 1.27 at frames 8 / 24 / 120 (three-seed mean).
An arm passes at or above that row less 0.05 at every frame: 1.20 / 1.32 / 1.22. A stream clip must also be inside 8.0 s on the
device (denoise + decode) and show no more flicker than the served arm (a change counts from 3%).
RULE-BLUR.txt and TABLE-BLUR.txt stay as written (their line was 1.40 on the whole frame).

How these rows were read. TABLE-BLUR.txt's rows are whole frame for every arm but q7ah, so every clip was read again with the
chat's tool: /home/smarton/chat-run/perframe.py (sha256 $(sha256sum /home/smarton/chat-run/perframe.py | cut -c1-12), file time $(date -r /home/smarton/chat-run/perframe.py '+%H:%M %Z')), MARGIN=16, start picture
chili/ex4-first.jpg, python3 -I, read-only; rows in pf16/ ($(ls "$R/pf16" | grep -c '\.txt$') clips), made by tt-project/t1333/reread16.sh. Our cropped exports read the same
with and without the margin (within 0.01); Console's stretched clip is the one that changes. Flicker (still pixels) reads about
6% higher (4.4 to 7.1%, 96 clips) with the margin left out for every clip, so flicker is compared margin row against margin row. The q7ah rows of
TABLE-BLUR.txt were already margin rows, set there against whole-frame q7a flicker: that comparison is redone here.
Clip: 10 s 1344x768 first+last-frame, hedgehog ex4, seeds 44 / 42 / 43, same start noise per seed in every arm, ltx-rt f08d45a1ebf1,
blx04 jobs 725, 726, 727, 730. Detail = variance of the Laplacian as a share of the start picture's. Raw export = x264 veryfast
crf 17 from lossless frames. Seconds = denoise + decode, mean of the timed clips (TABLE-BLUR.txt section 2).
Columns: f0 f8 f24 f120 = three-seed mean detail; 8/24/120 = P pass or m miss per frame; flicker with its change against the
served arm of the same model in the same export ("over" = 3% or more above it); all = PASS only with PPP, inside 8.0 s and no "over".
No person has watched these clips.

EOF
    "$CPU" "$PY" -I "$T/t1333/rejudge.py" rejudge
    cat <<'EOF'

The sharpened rows are serving's export filter (unsharp=5:5:0.5:5:5:0) on the same frames: a measure, never the fix. It lifts
the number by boosting edges that are already there and raises flicker; no row above is a pass because of it.

== VBench (three fast dimensions, three-seed mean; change against the served arm; AGAINST = down by more than the served arm's seed spread) ==
EOF
    "$CPU" "$PY" -I "$T/t1333/rejudge.py" vbench
    cat <<'EOF'
The q7ah clips (job 730) were not scored with VBench.

== q7ah (old Eros, higher-fidelity matmuls, job 730): the chat's tool on the raw export beside the read from lossless frames ==
frames 0 / 8 / 24 / 120, three-seed mean
EOF
    "$CPU" "$PY" -I "$T/t1333/rejudge.py" q7ah
    [ -f "$T/t1333/why-olderos.txt" ] && { echo; cat "$T/t1333/why-olderos.txt"; }
} > "$out" 2>&1
mv "$out" "$R/REJUDGE.txt"
wc -l "$R/REJUDGE.txt"
