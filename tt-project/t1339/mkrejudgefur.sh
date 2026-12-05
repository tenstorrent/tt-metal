#!/bin/bash
# Task 1339: write REJUDGE-FUR.txt (task 1315's blur arms on the fur window, the rule of 06:25 PST 12-05,
# LINE-0625.txt) from the fur-window rows (pffur/, rereadfur.sh), task 1333's flicker rows (pf16/) and
# TABLE-BLUR.txt's device seconds. Reads only; the one file it writes is REJUDGE-FUR.txt (via a temp file beside it).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-4step
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
TOOL=/home/smarton/chat-run/perframe.py
export TZ=America/Los_Angeles
out="$R/REJUDGE-FUR.txt.tmp.$$"
{
    cat <<EOF
REJUDGE-FUR.txt: task 1315's blur arms on the fur window, against TT Console LightX2V (task 1339, written $(date '+%H:%M %Z %Y-%m-%d'))

Rule: LINE-0625.txt beside this file (written 06:37 PST 12-05, before any read; sha256 $(sha256sum "$R/LINE-0625.txt" | cut -c1-64)).
Measure: $TOOL (sha256 $(sha256sum "$TOOL" | cut -c1-64)),
BOX=100,330,320,240 (x 100-420, y 330-570 of 1344x768), MARGIN=16, start picture chili/ex4-first.jpg, python3 -I, read-only, through
fasth3-cpu. Rows in pffur/ ($(ls "$R/pffur" | grep -c '\.txt$') clips), made by tt-project/t1339/rereadfur.sh.
Detail = variance of the Laplacian of the window as a share of the start picture's same window. Frames 8 / 24 / 120, three-seed mean
(seeds 44 / 42 / 43), raw export (x264 veryfast crf 17 from lossless frames).
Line = Console's row less 0.3: 2.09 / 2.15 / 2.01. In the table P = at or above the line at that frame, m = below it, in the order
frames 8, 24, 120. The sharpened export (unsharp=5:5:0.5:5:5:0) is read beside the raw one as a measure and never makes a pass by
itself. A pass also needs the 2x crop of the window to show single strands beside Console's crop (section 5) and still-pixel flicker
not above the served arm's (a change counts from 3%).
Flicker: task 1333's MARGIN=16 whole-frame rows (pf16/), not measured again. Seconds: denoise + decode on the device, mean of the
timed clips (TABLE-BLUR.txt section 2). lift = mean over the three frames of the arm's raw detail less its served arm's.
Clips: 10 s 1344x768 first+last-frame, hedgehog ex4, same start noise per seed in every arm, ltx-rt f08d45a1ebf1, blx04 jobs 725,
726, 727, 730 (task 1315). Console's clips: /home/smarton/chat-run/cb/b1/ttc-s44.mp4, ttc-s42.mp4, ttc-s43.mp4.
RULE-BLUR.txt, TABLE-BLUR.txt and REJUDGE.txt stay as written (their lines were on the whole frame).

VERDICT. No arm of task 1315 reaches Console's fur row on the raw export, at any of the three frames; no arm shows single fur
strands in the crop. Several arms reach the line only on the sharpened export, which is not a pass and not a fix: in the crop the
sharpen raises edge contrast and no strand appears. Console's row was reproduced exactly (2.39 / 2.45 / 2.31).
Beside them, the chat's clip of our own LightX2V as served (lx-s44/42/43, serving box om-f2-gbh02, cb/b1/page.json; not an arm of
task 1315, its own export, and whether a sharpen is in it is not on record here) reads 2.70 / 2.96 / 3.69: above Console's row.
The chat's HyperFlow clip reads 1.82 / 1.81 / 2.10 and its Mystic clip 1.21 / 1.36 / 1.96. So on this window the softness is not in
everything our tree renders: it is in the Eros and Mystic low-step clips.
No person has watched these clips: the crop look in section 5 is an AI look.

== 1. The table: Console on top, old Eros first, then ErosMax ==
EOF
    $CPU $PY -I "$T/t1339/furjudge.py" table
    cat <<EOF

== 2. The fur row frame by frame (raw export, three-seed mean) ==
EOF
    $CPU $PY -I "$T/t1339/furjudge.py" byframe
    cat <<EOF
Where the softness enters: at frame 0, and the gap opens between frames 4 and 8.
- Frame 0: our first frame holds less fine detail in the window than Console's (0.84 to 1.17 of the start picture's against 1.31).
  The served arms sit below the start picture itself (old Eros 0.84, ErosMax 0.88); Console's sits above it.
- Frames 1-2: the arms with more forwards dip (ErosMax + 3 refine forwards 1.17 to 0.98, old Eros best arm 1.12 to 0.96) and
  rise again from frame 4. The served arms stay flat (0.82 to 0.93).
- Frames 4 to 8: Console goes from 1.47 to 2.39 (frame 6 is already 2.08 to 2.18 on each seed); ours rise slowly (ErosMax served
  0.99 to 1.14, old Eros served 1.03 to 1.20, two passes 1.33 to 1.56).
- It does not recover. Frame 24: served 1.27 (ErosMax) and 1.45 (old Eros), best arm 2.01 (two passes), Console 2.45. Frame 120:
  served 1.31 and 1.13, best 1.76 (ErosMax + 3 refine forwards), Console 2.31. Old Eros arms fall back at frame 120 (1.08 to 1.41).
Part of Console's jump at frames 4 to 8 is content, not sharpness alone: in its clips the hedgehog opens its mouth wide (teeth) and
its head rises 44 to 52 px (section 4, section 5). Console's clip is also stretched, not cropped (task 1333), so its window does
not hold exactly the same patch of the picture as ours.

== 3. Per seed, frames 8 / 24 / 120 ==
EOF
    $CPU $PY -I "$T/t1339/furjudge.py" seeds
    cat <<EOF

== 4. Does the window still hold the fur? (the subject's offset, tt-project/t1339/furcrops.py offset) ==
The window was not shifted for any judged row. The offset is the place where the start picture's window matches the frame best
(blurred luma, search +-64 px in steps of 4). Console's subject moves up 44 to 52 px by frames 8 and 24 and 20 px at frame 120;
ours move up 12 to 44 px at frame 8 and less after. The 320x240 window still holds the face and upper chest in every clip checked
(crop sheet, seed 44). Read at the shifted window, our rows change by at most 0.08 and Console's rise (to about 2.48 / 2.62 / 2.50),
which would only raise the line: no P or m changes.
A chest-only window (BOX=330,530,90,40, rows in pfchest/) was tried as a side check and is not usable against Console: its subject
moves through so small a window (luma +25 to +30 there at frame 8). On our arms it ranks them as the fur window does (ErosMax served
1.14 / 0.92 / 0.98, two passes 1.72 / 1.61 / 1.62).
EOF
    cat "$T/t1339/offsets.txt"
    cat <<EOF

== 5. Crop sheet, seed 44 (an AI look; no person has watched the clips) ==
$R/crops-fur-s44.jpg (sha256 $(sha256sum "$R/crops-fur-s44.jpg" | cut -c1-16)): the fur window at 2x, rows Console, ErosMax served
raw, ErosMax served sharpened, ErosMax two passes 4+3, old Eros served, old Eros best arm; columns start picture, frames 8, 24, 120.
The window holds the hedgehog's face and upper chest, not chest fur alone.
- Console shows single fur strands on chest and cheeks at all three frames, and a different pose: mouth wide open with teeth at
  frames 8 and 24, head turned at 120.
- None of our arms shows single strands: the fur is smooth. The sharpened export only raises edge contrast. Two passes 4+3 is the
  crispest of ours (eyes, spines, a hint of chest texture) and still short of Console. The old Eros arms are the softest and have
  the eyes closed at frame 120.
So no arm passes the crop condition either.

== 6. A clip made with the card's own ComfyUI workflow on CPU ==
None exists in the project's records for the hedgehog ex4 start picture, for ErosMax or for old Eros (4 searches of the records).
The ComfyUI CPU reference work on record (tasks 1170, 1176 and 1182, order o423) compares single forwards of the ErosMax low-step
file on text scene c4, seed 42, at 448x256; there is nothing for old Eros. /home/smarton/fasth3/private/console-compare/READ.txt
(task 1311) names the card and workflow files and says no arm was measured. So nothing here shows what detail the model itself
gives on this picture at the card's settings.
EOF
} > "$out" 2>"$R/log/mkrejudgefur.err" && mv "$out" "$R/REJUDGE-FUR.txt"
wc -l "$R/REJUDGE-FUR.txt" | cut -c1-120
