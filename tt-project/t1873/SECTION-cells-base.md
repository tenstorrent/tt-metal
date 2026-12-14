## Added 2026-12-14 02:30 PST (task #1873): LightX2V + sheet, arm (s7): scene B with a still-camera prompt (one job)

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08 (borrowed, device jobs only through tt-buddy's broker), tree ltx-rt b5fe2096ada7 on build
a29b7b89691c, the arms, pictures, sheet, seeds and start noise of task #1857's section above (arm (s7): the ref2v
8-step adapter v1.0 at strength 0.7, 8 forwards, shifts 12 / 3, dense, `MINIMAX_H3_DYNAMIC_LENGTH=0`; the twin: the
4-step reference arm as served, sparse). One broker job (102, tag `bfla`, sent 02:00:57 PST, RC 0, 381 s): cell B-fl
(start + last pictures) with the twin and arm (s7) on seeds 42-44, and arm (s7) with a start picture only on seed 42.
The one change against task #1857: the prompt holds the camera still ("A still, locked-off camera looks along a quiet
old-town street ...", `tt-project/t1873/in-B/prompt.txt`, sha256
1ac08a60e9eafb91199d73c50d7d3f14969f5e5b2fb8c37f7a87ae9c5cc8e281). No further job was added for this read; nothing
went to ltx-rt or to the serving project.

Verdicts by `tt-project/t1857/RULE-fl.txt`, unchanged (P = 131.2, last picture 103.1), and the look at frames 8 / 24 /
60 / 120 / 180 / 235 and 218 / 226 / 234 / 240 / 242 of each clip (one reader per seed, seven frames checked again by
the task; `tt-project/t1873/look1873.json`).

Answer: arm (s7) does not hold on scene B with the still-camera prompt: 0 of 3 with start + last pictures (the twin
also 0 of 3), and its start-picture-only clip fails the look. So arm (s7) holds on scene A only; no fix known for
LightX2V with picture references and first + last. No preset is proposed and no job is added.
- The prompt did not hold the camera. In all seven clips the camera pans right (the background tool reads a camera
  move of 3.7-5.4 px on the six clips with start + last pictures; on scene A's seed-42 twin it read 0.006). With start + last pictures the two pictures are a pan
  apart, so the clip has to move. With a start picture only the camera still pans over frames 8-60, and from frame 120
  the whole frame is the reference-sheet layout.
- So the pan wording of the prompt is not the cause: taking it out changed no verdict. A clip of scene B with a camera
  that really stays still was not obtained, so this job cannot separate the camera move from the scene and its sheet.
  What it does show: on this scene both arms fail, the twin too (0 of 3 here and in task #1857).
- What the still-camera prompt changed for arm (s7): the last second is clean on 3 of 3 (task #1857, pan prompt:
  0 of 3). The level (middle -32 to -38 against the start picture) and the look still fail: the frame turns into the
  sheet layout on seed 42, and seeds 43 and 44 are a ghosted double view of the two pictures with garbled sign letters.
- Soft: 0 of 3 (sharpness of arm (s7) against the twin at frames 24 / 120: 1.06 / 1.11, 1.13 / 1.07, 0.97 / 1.13).

Cell B-fl (scene B, still-camera prompt; start + last pictures), raw clips, levels in grey levels against the start picture:

| seed | arm | f8 / f24 / f120 | middle M-P (kept) | reference held | look clean | last frame: level vs last picture, content | flash / jump / fade | raw still flicker | equal-encode flicker (ratio to twin) | verdict | what the look shows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 4-step twin (as served) | -13.2 / -28.4 / -42.2 | -42.2 (no) | yes | no | -3.9 (yes), yes | 0.2 / 7.8 / -0.3 (yes) | 5.29 | 5.03 | fail | the reference sheet (cat panels, black bars) lies over the street at frames 24-180; the camera pans right; the cat walks in the street at 8, 24, 120 |
| 42 | arm s7 (8 steps, strength 0.7) | -14.2 / -20.3 / -37.1 | -38.0 (no) | yes | no | -2.5 (yes), yes | 0.3 / 10.5 / +0.7 (yes) | 4.08 | 3.86 (0.77x) | fail | the frame turns into the reference-sheet layout (cat panels, black bars, the street only in a strip) at frames 60-120 and dissolves back at 180; double exposure at 24; extra women; the camera pans right |
| 43 | 4-step twin (as served) | -11.2 / -22.5 / -41.9 | -49.8 (no) | yes | no | -3.8 (yes), yes | 0.2 / 2.6 / +0.6 (yes) | 6.84 | 6.52 | fail | the camera pans right, then cuts to a low close-up of a doorway at frame 180 and back; the cat is in the street at 8, 24, 120, 180; nothing doubled |
| 43 | arm s7 (8 steps, strength 0.7) | -12.1 / -17.5 / -33.2 | -32.6 (no) | yes | no | -3.5 (yes), yes | 0.2 / 2.5 / +0.2 (yes) | 7.83 | 7.52 (1.15x) | fail | frames 24-180 are a ghosted double exposure of the two views (two lamps, two drainpipes, ghost arches); sign letters garbled (EANIENENEEIUR); the camera pans right; the cat is in the street at 24-180 |
| 44 | 4-step twin (as served) | -9.2 / -32.6 / -46.7 | -48.6 (no) | yes | no | -3.6 (yes), yes | 7.6 / 31.8 / +53.0 (no) | 8.63 | 8.32 | fail | a giant ginger cat sits on the roofs at frames 24-60 beside one or two small cats; the camera pans right and pushes in; jump to a close-up of the doors at 218 |
| 44 | arm s7 (8 steps, strength 0.7) | -9.8 / -17.1 / -34.8 | -32.5 (no) | yes | no | -3.0 (yes), yes | 0.5 / 9.7 / +1.9 (yes) | 8.68 | 8.37 (1.01x) | fail | a long blend of the two views at frames 24-180 (doubled postbox, lamp and woman, ghost arches); sign letters garbled (EANTEN INENIURIUR); the camera slides right; small cat at 8-60; frame 218 clean at page size |

B-fl 4-step twin (as served): pass 0 of 3 (level kept 0, reference held 3, look clean 0, last frame meets the last picture 3, clean last second 2).
B-fl arm s7 (8 steps, strength 0.7): pass 0 of 3 (level kept 0, reference held 3, look clean 0, last frame meets the last picture 3, clean last second 3).

Seconds per clip (not clean: host load 45-70 on the box, chip clock read inside the job): s7 s42 23.6 s, load 44, clock 1350-1350 MHz; s7 s43 23.2 s, load 49, clock 1350-1350 MHz; s7 s44 23.0 s, load 51, clock 1350-1350 MHz; tw s42 12.9 s, load 50, clock 1350-1350 MHz; tw s43 12.5 s, load 50, clock 1350-1350 MHz; tw s44 12.5 s, load 50, clock 1350-1350 MHz

Cell B-start (scene B, still-camera prompt; start picture only), raw clips, levels in grey levels against the start picture:

| seed | arm | f8 / f24 / f120 | middle M-P (kept) | reference held | look clean | raw still flicker | equal-encode flicker (ratio to twin) | verdict | what the look shows |
|---|---|---|---|---|---|---|---|---|---|
| 42 | arm s7 (8 steps, strength 0.7) | -7.6 / -14.0 / -20.5 | -19.7 (yes) | yes | no | 1.93 | 1.66 | fail | the camera pans right over frames 8-60 (doubled postbox and lamp, sign reads EANIEN NETAVANEY), then the whole frame is the reference-sheet layout with black bars from frame 120 to the end; the cat is by the postbox at 8-60 |

B-start arm s7 (8 steps, strength 0.7): pass 0 of 1 (level kept 1, reference held 1, look clean 0).

Seconds per clip (not clean: host load 45-70 on the box, chip clock read inside the job): s7 s42 24.9 s, load 53, clock 1350-1350 MHz

Flicker, both scales (still pixels, grey levels; the still share is only 8-13% of the frame because the camera moves):
- equal encode (x264 veryfast crf 23): arm (s7) 3.86 / 7.52 / 8.37 on seeds 42 / 43 / 44, the twin 5.03 / 6.52 / 8.32;
  ratio arm (s7) to the twin 0.77 / 1.15 / 1.01. Raw clips: arm (s7) 4.08 / 7.83 / 8.68, the twin 5.29 / 6.84 / 8.63.
- TT Console LightX2V: no Console clip of scene B exists, so there is no Console figure and no 'at or under Console'
  answer for this scene.

Background stability of cell B-fl (tool `tt-project/t990/bgstab.py` on the equal encodes; the twin's figure in
brackets; the twin is sparse and no dense full-resolution clip of scene B exists; both sides fail the look and the
camera moves in every clip, so these figures are not a pass line):

| seed | arm | swim mean, px (twin) | swim p95, px (twin) | warp error (twin) | static share (twin) | camera move, px (twin) | valid |
|---|---|---|---|---|---|---|---|
| 42 | s7 | 0.621 (0.072) | 2.95 (0.24) | 13.87 (3.57) | 0.13 (0.25) | 5.418 (4.838) | yes |
| 43 | s7 | 0.204 (0.774) | 0.64 (1.83) | 7.24 (9.91) | 0.84 (0.80) | 5.41 (4.184) | yes |
| 44 | s7 | 0.087 (0.932) | 0.28 (2.25) | 5.80 (12.71) | 0.86 (0.44) | 5.02 (3.675) | yes |

VBench rows of scene A (cell A-fl, the twin and arm (s7), seeds 42-44): see the line added under task #1857's section.

Files: page with the playable pairs (twin left, arm (s7) right, 1280 px wide) and the table
`/home/smarton/fasth3/private/fl2v-ref/s7-still/index.html`; rows `/home/smarton/fasth3/data/t1873/out/`, equal
encodes and pairs `/home/smarton/fasth3/data/t1873/post/`, background rows `/home/smarton/fasth3/data/t1873/bg/`;
kit and notes `tt-project/t1873/`.
