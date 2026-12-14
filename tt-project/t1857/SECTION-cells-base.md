## Added 2026-12-14 01:24 PST (task #1857): LightX2V + sheet: arm (s7) with start + last pictures and on a second scene; seconds beside the 4-step clip

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08 (borrowed, device jobs only through tt-buddy's broker), tree ltx-rt b5fe2096ada7 on build
a29b7b89691c, base H3 with the reference transformer (task ref2va), 10 s clips of 243 frames at 1344x768, seeds 42-44,
both arms of a cell in one broker job from the same start noise, one model load per arm, the first clip of each
process (seed 41) not kept. No pipeline change; nothing went to the serving project or to ltx-rt.
- Arm (s7): the ref2v 8-step adapter v1.0 (`minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`, 1,383,677,808
  bytes, sha256 9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2) at lora_strength 0.7, 8 forwards,
  video shift 12 / audio shift 3, dense. Model card: the authors' card states no shifts for the ref2v 8-step file
  (task #1831's read of it); 12 / 3 are the shifts of their ref2v 4-step config, and strength 0.7 is task #1831's
  finding, not a value from the card.
- Arm (tw), the twin: the 4-step reference adapter v1.0 at strength 1.0, 4 forwards, shifts 12 / 3, preset
  `lightx2v-ref` (sparse), as served today.
- Arm (s6): as (s7) with 6 forwards (the owner's agent's message id 5688: one try, only if (s7) passes with first +
  last). The rule file does not name it; it is read by the same rule.
- Cells: A-fl = the scene of task #1831 (garden-centre counter, camera still, `ref-cells-base/in-novel`) with start +
  last pictures; B-start and B-fl = a second scene with its own sheet (old-town street, the prompt asks for a camera
  pan; the sheet's ginger cat is in neither picture), start picture only and start + last.
- Jobs: A-fl broker job 065 (12-13 23:52 PST), B-fl 068, B-start 071, A-fl (s6) 073 (12-14 00:13-00:45 PST), all
  ended with code 0. Render times of the clips: A-fl (tw) 00:00-00:01, (s7) 00:04, (s6) 00:42; B-fl (tw) 00:15, (s7)
  00:18-00:19; B-start (tw) 00:26-00:27, (s7) 00:30-00:31 PST 12-14.

Rule, written before any clip (`tt-project/t1857/RULE-fl.txt`, commit 0f50dedb0de7, 12-13 23:37 PST): task #1831's
lines (level kept: the middle, mean level of frames 60-180, within 20 of the start picture's level P; reference held:
the sheet's ginger cat on screen at one of frames 8 / 24 / 60 / 120 / 180 / 235; look clean: no doubled object or
character, repeated product or sign, text with extra letters, sheet panel in the frame, cut to another camera; soft:
sharpness at frame 24 or 120 under 0.80 of the twin's) plus, for cells with a last picture: the last frame meets the
last picture (level of frame 242 within 10 of the picture's level L, and the content by look) and a clean last second
(no flash: level step over 4.0 in frames 219-242; no jump: a frame difference over 3 times the clip's median and over
6.0; no fade: level of 242 against 218 over 10, or a dissolve by look). A cell passes for an arm only with 3 of 3 and
soft on none. No verdict here is a paired difference against the twin.

Answer: arm (s7) holds with start + last pictures on scene A (3 of 3; the twin 0 of 3 there), and it does not hold on
the second scene (0 of 3 on B-start and on B-fl). So it is not yet the fix to serve: no preset is proposed. On scene B
arm (s7) shows a second exposure laid over the picture (two postboxes, two lamps, lettering twice), panels of the
reference sheet or the whole sheet in the frame, and with a last picture a dissolve into it from about frame 218. The
4-step twin does not pass scene B either (0 of 3 on both cells), but its look is clean on 2 of 3 with first + last.
Arm (s6), 6 forwards, passes cell A-fl 3 of 3 by the same rule; it was not run on scene B.

Seconds per 10 s clip, each from its job's own log, both arms in the same job, chip clock 1350 MHz, 1-minute host load
59-68 on 64 CPUs: not clean. Arm (s7) 22.5-24.3 s, the twin 12.3-13.6 s, arm (s6) 17.9-18.6 s. Arm (s7), cell A-fl,
seed 42: 1.13 s before the first forward + 0.25 s set-up + 20.98 s of forwards (8 x 2.62 s) + 1.50 s after = 23.87 of
the clip's 23.89 s. A clean time (the box's CPU renders stopped, load under 8) is with the new harness task (update of
01:10 PST 12-14); this task sent no job for it.

luma lines are read on raw clips; the serving host corrects them for users

Cell A-fl: scene A (garden-centre counter, camera still), start + last pictures. Start picture's level P = 128.5.

| arm | seed | f8 | f24 | f120 | middle M-P | level kept | held | look clean | sharp/twin f24, f120 | last-L | last frame meets | flash / jump (m) / fade | clean last second | pass | seconds | forwards | load | still flicker raw (share still) | x twin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s6 | 42 | -6.7 | -8.1 | -8.9 | -9.0 | yes | yes | yes | 1.02, 1.01 | -3.4 | yes | 0.58 / 5.83 (2.53) / +0.3 | yes | yes | 18.64 | 6 | 66 | 1.76 (0.82) | 1.21 |
| s6 | 43 | -5.9 | -8.0 | -8.3 | -9.1 | yes | yes | yes | 0.98, 0.93 | -3.1 | yes | 0.52 / 6.79 (2.58) / +1.5 | yes | yes | 18.07 | 6 | 66 | 1.61 (0.52) | - |
| s6 | 44 | -5.9 | -7.6 | -7.6 | -8.5 | yes | yes | yes | 0.96, 0.92 | -3.4 | yes | 0.41 / 6.00 (2.23) / -0.3 | yes | yes | 17.89 | 6 | 68 | 1.53 (0.78) | - |
| s7 | 42 | -6.8 | -8.9 | -9.6 | -9.6 | yes | yes | yes | 1.01, 1.01 | -3.2 | yes | 0.64 / 5.95 (2.41) / -0.3 | yes | yes | 23.89 | 8 | 66 | 1.60 (0.69) | 1.10 |
| s7 | 43 | -6.2 | -8.2 | -9.3 | -9.8 | yes | yes | yes | 0.97, 0.94 | -3.2 | yes | 0.39 / 6.47 (2.64) / +1.5 | yes | yes | 23.18 | 8 | 64 | 1.76 (0.60) | - |
| s7 | 44 | -6.2 | -8.3 | -8.3 | -9.0 | yes | yes | yes | 0.96, 0.92 | -3.5 | yes | 0.39 / 6.18 (2.20) / +0.2 | yes | yes | 23.06 | 8 | 63 | 1.55 (0.77) | - |
| tw | 42 | -11.7 | -13.1 | -14.0 | -12.7 | yes | yes | yes | 1.00, 1.00 | -3.4 | yes | 0.50 / 6.46 (2.08) / +1.8 | NO | NO | 13.38 | 4 | 64 | 1.46 (0.80) | 1.00 |
| tw | 43 | -14.2 | -46.7 | -60.6 | -58.9 | NO | yes | yes | 1.00, 1.00 | -3.2 | yes | 2.40 / 21.72 (5.13) / +26.1 | NO | NO | 12.55 | 4 | 63 | 5.94 (0.01) | - |
| tw | 44 | -5.0 | -44.6 | -46.4 | -46.8 | NO | yes | NO | 1.00, 1.00 | -3.2 | yes | 0.33 / 7.76 (3.42) / +1.6 | yes | NO | 12.89 | 4 | 64 | 4.98 (0.01) | - |

- A-fl tw: does not pass (0 of 3; level kept 1/3, reference held 3/3, look clean 2/3, last frame meets 3/3, clean last second 1/3, soft 0/3); seconds 13.38 / 12.55 / 12.89 at host load 64 / 63 / 64 (not clean)
- A-fl s7: PASSES (3 of 3; level kept 3/3, reference held 3/3, look clean 3/3, last frame meets 3/3, clean last second 3/3, soft 0/3); seconds 23.89 / 23.18 / 23.06 at host load 66 / 64 / 63 (not clean)
- A-fl s6: PASSES (3 of 3; level kept 3/3, reference held 3/3, look clean 3/3, last frame meets 3/3, clean last second 3/3, soft 0/3); seconds 18.64 / 18.07 / 17.89 at host load 66 / 66 / 68 (not clean)

What shows, by clip: s6 s42: cat at 60, 120, 180; the rabbit moves fast at 240; s6 s43: cat at 24, 60, 120, 180; the rabbit moves fast at 240; s6 s44: cat at 24, 60, 120, 180; s7 s42: cat at 60, 120, 180; at 120 the hose reel shows as a plain tub (an object change); s7 s43: cat at 60, 120; camera still; s7 s44: one cat at 24, 60, 120, 180; tw s42: cat at 24 (partly), 60, 120, 180; price tag text changes by frame 24; tw s43: cat at 60, 120; dark from 24 to 218, brightens 218-226; a plant shelf of neither picture; tw s44: the cat is on screen twice at 60 and 120; dark middle; shelves with bottles appear.

luma lines are read on raw clips; the serving host corrects them for users

Cell B-start: scene B (old-town street, camera pan), start picture only. Start picture's level P = 131.2.

| arm | seed | f8 | f24 | f120 | middle M-P | level kept | held | look clean | sharp/twin f24, f120 | pass | seconds | forwards | load | still flicker raw (share still) | x twin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s7 | 42 | -15.2 | -20.6 | -20.6 | -27.9 | NO | yes | NO | 1.02, 1.04 | NO | 23.35 | 8 | 62 | 6.67 (0.11) | - |
| s7 | 43 | -16.8 | -28.7 | -32.3 | -28.9 | NO | yes | NO | 1.04, 1.08 | NO | 22.52 | 8 | 62 | 10.90 (0.12) | - |
| s7 | 44 | -13.8 | -28.2 | -19.0 | -18.5 | yes | yes | NO | 1.05, 1.04 | NO | 22.51 | 8 | 64 | 9.12 (0.08) | - |
| tw | 42 | -8.3 | -18.2 | -32.3 | -32.9 | NO | yes | NO | 1.00, 1.00 | NO | 12.82 | 4 | 65 | 9.03 (0.12) | - |
| tw | 43 | -7.4 | -15.5 | -33.4 | -33.5 | NO | yes | NO | 1.00, 1.00 | NO | 12.27 | 4 | 62 | 8.52 (0.12) | - |
| tw | 44 | -9.3 | -17.9 | -39.9 | -38.2 | NO | yes | NO | 1.00, 1.00 | NO | 12.34 | 4 | 63 | 9.74 (0.09) | - |

- B-start tw: does not pass (0 of 3; level kept 0/3, reference held 3/3, look clean 0/3, soft 0/3); seconds 12.82 / 12.27 / 12.34 at host load 65 / 62 / 63 (not clean)
- B-start s7: does not pass (0 of 3; level kept 1/3, reference held 3/3, look clean 0/3, soft 0/3); seconds 23.35 / 22.52 / 22.51 at host load 62 / 62 / 64 (not clean)

What shows, by clip: s7 s42: cat at 60, 120; two postboxes at 60; sheet panels at 120, the whole sheet with black bars at 180 / 235 (cut); s7 s43: cat at 60; a second exposure over frames 8-60 (two postboxes), a second shop sign; s7 s44: cat at 24, 60; two postboxes at 24; the whole sheet in frame at 180 / 235 (cut); tw s42: cat at 8-180; sign text with other letters, shop name repeated at 180 / 235; tw s43: cat at 8-120; sign text with other letters, a new shopfront with made-up text; tw s44: cat at 24-120; red shopfront twice at 120 / 180, sign repeated.

luma lines are read on raw clips; the serving host corrects them for users

Cell B-fl: scene B (old-town street, camera pan), start + last pictures. Start picture's level P = 131.2.

| arm | seed | f8 | f24 | f120 | middle M-P | level kept | held | look clean | sharp/twin f24, f120 | last-L | last frame meets | flash / jump (m) / fade | clean last second | pass | seconds | forwards | load | still flicker raw (share still) | x twin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s7 | 42 | -14.8 | -22.6 | -35.3 | -34.4 | NO | yes | NO | 1.04, 1.10 | -3.0 | yes | 0.69 / 18.99 (6.66) / +1.4 | NO | NO | 24.27 | 8 | 66 | 6.01 (0.09) | - |
| s7 | 43 | -12.6 | -20.0 | -31.4 | -32.4 | NO | yes | NO | 1.05, 1.08 | -3.2 | yes | 0.42 / 12.22 (11.34) / +1.8 | NO | NO | 23.16 | 8 | 66 | 7.88 (0.09) | - |
| s7 | 44 | -12.1 | -20.2 | -34.5 | -33.0 | NO | yes | NO | 1.02, 1.13 | -2.6 | yes | 0.49 / 21.20 (10.96) / +2.7 | NO | NO | 23.10 | 8 | 65 | 8.64 (0.10) | - |
| tw | 42 | -10.3 | -24.1 | -35.4 | -33.0 | NO | yes | NO | 1.00, 1.00 | -4.1 | yes | 0.27 / 8.91 (9.51) / -0.5 | yes | NO | 13.57 | 4 | 59 | 7.84 (0.08) | - |
| tw | 43 | -8.3 | -17.9 | -33.7 | -33.1 | NO | yes | yes | 1.00, 1.00 | -4.0 | yes | 0.21 / 3.96 (9.60) / +0.4 | yes | NO | 12.56 | 4 | 61 | 7.50 (0.11) | - |
| tw | 44 | -8.2 | -17.5 | -34.9 | -34.0 | NO | yes | yes | 1.00, 1.00 | -4.0 | yes | 0.40 / 12.16 (10.96) / +0.7 | yes | NO | 12.71 | 4 | 61 | 8.95 (0.12) | - |

- B-fl tw: does not pass (0 of 3; level kept 0/3, reference held 3/3, look clean 2/3, last frame meets 3/3, clean last second 3/3, soft 0/3); seconds 13.57 / 12.56 / 12.71 at host load 59 / 61 / 61 (not clean)
- B-fl s7: does not pass (0 of 3; level kept 0/3, reference held 3/3, look clean 0/3, last frame meets 3/3, clean last second 0/3, soft 0/3); seconds 24.27 / 23.16 / 23.10 at host load 66 / 66 / 65 (not clean)

What shows, by clip: s7 s42: cat at 60-180; lamp twice at 24 / 180, postbox twice at 60, sheet panels at 60 / 120; dissolve at 218; s7 s43: cat at 24-120; a second exposure at 24-180 (two postboxes, two lamps); faint at 218; s7 s44: several cats at 24-180; two postboxes, two lamps, lettering laid twice; second exposure until 226; tw s42: cat at 8, 24, 60, 180; sheet panels at 24 / 60, cat cut-outs at 120; tw s43: cat at 8-120; nothing doubled, sign text as in the picture; tw s44: cat at 8-120; nothing doubled, sign text as in the picture.

luma lines are read on raw clips; the serving host corrects them for users

Still-area flicker of cell A-fl on the equal encode (x264 veryfast crf 23, no B-frames, decoded again), grey levels, beside TT Console's LightX2V clip of the same scene and seed (start + last picture, no reference sheet, its own render):

| arm | seed | ours on the equal encode (share still) | Console on the equal encode (share still) | at or under Console | raw, x twin |
|---|---|---|---|---|---|
| s6 | 42 | 1.40 (0.79) | 1.56 (0.81) | yes | 1.21 |
| s6 | 43 | 1.39 (0.52) | 1.72 (0.83) | yes | - |
| s6 | 44 | 1.17 (0.77) | 1.73 (0.89) | yes | - |
| s7 | 42 | 1.32 (0.66) | 1.56 (0.81) | yes | 1.10 |
| s7 | 43 | 1.55 (0.59) | 1.72 (0.83) | yes | - |
| s7 | 44 | 1.18 (0.75) | 1.73 (0.89) | yes | - |
| tw | 42 | 1.11 (0.79) | 1.56 (0.81) | yes | 1.00 |
| tw | 43 | 5.66 (0.01) | 1.72 (0.83) | - | - |
| tw | 44 | 5.00 (0.01) | 1.73 (0.89) | - | - |

Columns f8, f24, f120 and middle are the level minus the start picture's level P (luma lines are read on raw clips;
the serving host corrects them for users); last-L is frame 242's level minus the last picture's; sharp/twin is the
arm's sharpness as a share of the twin's at frames 24 and 120; flash / jump (m) / fade are the largest level step in
frames 219-242, the largest frame difference there with the clip's median in brackets, and level(242) - level(218);
load is the 1-minute host load at the clip's start; still flicker is the mean |frame n+1 - frame n| on the pixels that
stay put between frames 8 and 24, in grey levels, with the share of such pixels in brackets; x twin is its ratio
against the twin's, given only where both clips have a still share of 0.3 or more.

Read:
- Scene A with first + last: the dark middle the twin shows (middle 58.9 and 46.8 under the picture on seeds 43 and
  44, a jump and a fade of +26.1 before the last picture on seed 43, the cat twice on seed 44) is gone in arm (s7):
  middle 9.0-9.8 under the picture, the last frame 3.2-3.5 under the last picture's level, no flash, jump or fade, the
  cat on screen on every seed, sharpness 0.92-1.01 of the twin's. One object change by look: on seed 42 the hose reel
  shows as a plain tub at frame 120. The sign and price-tag lettering is the pictures' own (checked against first.png
  and last.png). Arm (s6) reads the same within 1 grey level and 0.01 of sharpness.
- Flicker, both scales. Against TT Console's LightX2V clip of the same scene and seed on the same encode: arm (s7)
  1.32 / 1.55 / 1.18 grey levels, Console 1.56 / 1.72 / 1.73: at or under Console: yes on 3 of 3; arm (s6) 1.40 /
  1.39 / 1.17: yes on 3 of 3; the twin 1.11 at seed 42: yes. Against the twin: 1.10 on raw clips at seed 42 (1.19 on
  the equal encode); arm (s6) 1.21. On seeds 43 and 44 the twin has no valid still-area read (1% of its pixels stay
  put, because the clip darkens between frames 8 and 24), so there is no ratio there. Limits: the Console clip is its
  own render (start + last pictures, the cat in the prompt, no reference sheet), and each clip has its own still mask.
- Scene B: the level line misses for both arms on every seed but one (middle 18.5-38.2 under the start picture). The
  camera pans there and the last picture is itself 28.1 under the start picture (L 103.1 against P 131.2), so this
  line says little about the recipe on scene B; the look decides it, and the look fails arm (s7) on 3 of 3 in both
  cells. The crop pair of cell B-fl, seed 43, shows the second exposure in motion beside the twin's clean window.
  Scene B has no still-area flicker read (8-12% of the pixels stay put under the pan) and no Console clip.
- Background stability of cell A-fl (tool `tt-project/t990/bgstab.py` on the equal encodes; the twin's figure in
  brackets; the twin is sparse and arm (s7) dense, so this is not a sparse-against-dense pair):

| seed | arm | swim mean, px (twin) | swim p95, px (twin) | warp error (twin) | static share (twin) | valid |
|---|---|---|---|---|---|---|
| 42 | s7 | 0.187 (0.164) | 1.01 (1.02) | 4.53 (3.65) | 0.65 (0.64) | yes |
| 42 | s6 | 0.168 (0.164) | 0.92 (1.02) | 4.19 (3.65) | 0.66 (0.64) | yes |
| 43 | s7 | 0.289 (0.525) | 1.68 (1.90) | 7.06 (11.67) | 0.67 (0.39) | yes |
| 43 | s6 | 0.270 (0.525) | 1.47 (1.90) | 7.16 (11.67) | 0.64 (0.39) | yes |
| 44 | s7 | 0.218 (0.250) | 1.42 (1.19) | 5.11 (9.74) | 0.72 (0.56) | yes |
| 44 | s6 | 0.210 (0.250) | 1.40 (1.19) | 5.10 (9.74) | 0.72 (0.56) | yes |

- VBench: owed. The scoring route had no usable host at 01:18 PST (`fasth3-score`: yyz2-d30u08's parity clip has not
  passed, yyz2-c21u08 did not answer, no exabox node usable; nothing is scored on blx04). List ready:
  `/home/smarton/fasth3/data/t1857/vb/list.txt`.

Not known: why arm (s7) lays a second exposure on scene B (the camera pan, the sheet's layout or the scene itself:
one scene cannot tell these apart); whether (s7) holds on a second scene with a still camera; whether (s6) holds
anywhere but cell A-fl; a clean time.

What serving the passing arm takes, or the next candidate: nothing is proposed for serving. Next candidates, each one
job: scene B with the camera held still (same pictures and sheet, a prompt with no pan) to separate the pan from the
scene; scene B with the 8-step file at strength 1.0 and with the v1.1 file (arms (e) and (v11) of task #1831) to see
whether the second exposure comes with strength 0.7.

Files: page with every clip's colour video and its frame-difference video (|frame - previous| x 8) directly under
it, one encode for all (x264 medium crf 18), render time, box and tree on each, and the two crop pairs at 2x in
motion: `/home/smarton/fasth3/private/fl2v-ref/s7-fl/index.html` (rows `rows.md`, `post.json`, `verdict.json` beside
it); frames and tables `/home/smarton/fasth3/data/t1857/out/<cell>/`; equal encodes and Console clips
`/home/smarton/fasth3/data/t1857/post/eq-*.mp4`, `/home/smarton/fasth3/data/t1857/console/`; background rows
`/home/smarton/fasth3/data/t1857/bg/`; raw frames on yyz2-d30u08 `/mnt/raid/smarton/fasth3-d30u08/t1857/out` (ledger
#10265); scripts and the rule `tt-project/t1857/`.
