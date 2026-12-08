<!-- Draft of the chat reply for the final hand-off (result.json `message`). Fill @SHA5@, the 4/6/8 s parts
     (marked @X...@), the times, and the rows block (tt-project/t1520/rowstable.sh). No AI tag on the chat. -->
**ErosMax colour trims at the other served lengths and shapes ([task #1520](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1520)), @TIME@ EST 12-08**

Every shape needs the trims: with them off, every clip starts 4-6 % more saturated than its start picture. Only the 1344x768 lengths @X: 5 s / 4, 5, 6 and 8 s@ pass my pass lines on three seeds and are on ltx-rt. 15 s, portrait and square miss line 1 by the letter and did not land.

| Shape (two passes, start picture) | Needed the trims | Line 1: colour within 0.98-1.02 of the picture at frames 0, 8, 24, 120 and last | On ltx-rt |
|---|---|---|---|
| 5 s 1344x768 | yes (off 1.05-1.12) | pass on 3 seeds (on 0.990-1.010) | [@SHA5S@](https://github.com/tenstorrent/tt-metal/commit/@SHA5@) |
| 4, 6, 8 s 1344x768 (added: served, not in the task's list) | @X@ | @X@ | @X@ |
| 15 s 1344x768 | yes (off 1.05-1.16) | miss: seed 44's last frame 1.081 (seeds 42 and 43 pass) | no |
| 768x1344 at 4, 5, 6, 8 s | yes at frame 0 (off 1.04-1.05) | miss on 12 of 12 from frame 8 on (on 0.81-1.06) | no |
| 768x768 at 4, 8, 10 s | yes (off 1.04-1.06 at frames 0-8) | miss on 9 of 9 at frame 24 or later (on 0.91-1.09) | no |
| 768x768 at 15 s | yes (off 1.05-1.08 at frames 0-8) | miss on 3 of 3 at frames 120 and last (on 0.94-1.09) | no |

Lines 2-4 hold on every pair, by construction: the luma planes of trims on and trims off are byte-equal on all @N@ pairs (the control from [task #1519](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1519)), so luma difference is 0.000, luma flicker 1.0000 of the twin and frame-0 sharpness 1.0000; chroma flicker is 0.92-0.96 of the twin. A luma stability measure (bgstab `--yplane`) would be the same number for both arms, so I did not run it.

Why the three shapes miss, from a second control that counts only the 16x16 blocks whose luma still shows the start picture (STILL.txt):
- 15 s 1344x768: a real rise the trims do not take out. On unmoved content the colour keeps rising after frame 8: trims on 1.02-1.06 by frames 120 and last, trims off 1.11-1.15. The trims hold frames 0-8 and keep frame 8's gain after it. Fixing it means a hold that follows the rise past frame 8: a trim-logic change, outside this task.
- Portrait: the trims as they are do not suit it. No clip has a ramp at frame 8 inside the trim's gains, so only the constant picture gain (0.952-0.964) applies. It puts frames 0-8 right (on 0.99-1.01 on unmoved content, off 1.03-1.06), but by frame 24 the clip's own colour is back at the picture's level (off 0.93-1.05) and the gain then leaves it 4-5 % under.
- Square 4, 8, 10 s: frames 0-24 on unmoved content read 1.00-1.05 with the trims on against 1.05-1.10 off; later frames cannot be read against the picture (under 11 % of the blocks still show it: the camera leaves the start picture). Square 15 s: frames 0-24 on unmoved content 0.99-1.00 on against 1.05-1.07 off.
The sheets and the difference videos show the same: trims off is visibly more saturated than the picture at frame 0, trims on matches it, and the frame-difference panels of both arms are alike.

Rows (colour over the start picture, trims on | trims off), blx04 jobs 186, 204, 212 @and 220@ on head 62f80d88bdf5:
```
@ROWS@
```
Files on blx04: `/home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt` (5 s: lines 1-3; 15 s: 4-6; portrait: 7-18; square: 19-30@; 4, 6, 8 s: 31-39@), `CONTROL.txt`, `STILL.txt`, and per clip `ex4s-<seconds>-<W>x<H>-s<seed>.png` (sheet) and `.mp4` (colour video with the frame-difference video under it).

Not landed, tested on CPU and on the device and ready on the task branch: 15 s 1344x768 (efafebb710b7), portrait (5c671da4a344), square (0d2c591fb8a3). Also on ltx-rt from this task: [f2edeb8e48a6](https://github.com/tenstorrent/tt-metal/commit/f2edeb8e48a6) (the cleanup the coordinator asked for in place of the yuv420-gate test).

Keys: `MINIMAX_H3_CHROMA_RAMP_TRIM=0` turns both trims off, `MINIMAX_H3_CHROMA_PICTURE_REF=0` only the picture gain. Notes sent to sulphur: 5 s at @T5@ EST@X: , 4/6/8 s at ... EST@.

Follow-ups filed: a hold past frame 8 for 15 s (16:9 and square); the decision on a line read on unmoved content for square 4/8/10 s; a different trim or none for portrait.
