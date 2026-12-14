
## Added 2026-12-13 16:35 PST (task #1802): LightX2V + sheet + one anchored picture, 4 against 8 forwards, and a last picture only

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08, tree b5fe2096ada7, one device job (t1802-1, 16:11 to 16:18 PST, 383 s), seeds 42-44, 243 frames at
1344x768. Same sheet (a ginger tabby that is in neither picture), start and last pictures, prompt and start noise as
task #1789's clips (the video, audio and anchor noise are equal per seed across every arm). Recipe as in task #1789:
transformer_ref + ref2v 4-step adapter v1.0, the pictures as anchored references, shifts 12 video / 3 audio. Rule written
and committed before any clip was opened: `tt-project/t1802/RULE-forwards.txt` (commit 55cd14ef8392, 15:59 PST), copy
`RULE-forwards.txt` beside this file. Lifted = frames 24 and 120 each within 8 levels of the plain twin's row on that
seed and no dark middle by the look.

Answer: 8 forwards do not lift it (0 of 3 seeds), and a last picture alone shows the fault too (3 of 3 seeds).

### Sheet + start picture: 4 against 8 forwards
The 4-forward arm is task #1789's lx-st clips, not rendered again: the same staged tree (b5fe2096ada7, build
a29b7b89691c) and inputs equal by sha256 (the sender's check before the job); this task's reader gives task #1789's
numbers on them. The 8-forward grid: video 1.0, 0.98824, 0.97297, 0.95238, 0.92308,
0.87805, 0.8, 0.63158, 0.0 (shift 12 over 9 even points; 4 forwards run 1.0, 0.97297, 0.92308, 0.8, 0.0), audio 1.0,
0.95455, 0.9, 0.83333, 0.75, 0.64286, 0.5, 0.3, 0.0 (shift 3).

Luma against the start picture at frames 8 / 24 / 120 (start picture 128.5):
| seed | plain twin | 4 forwards (task #1789's clip) | 8 forwards | 8 forwards under the twin at 24 / 120 (line 8) | mean of frames 60-180: twin / 4 / 8 | flicker twin / 4 / 8 |
|---|---|---|---|---|---|---|
| 42 | -1.9 / -3.5 / -6.9 | -17.8 / -44.8 / -61.5 | -17.4 / -44.9 / -63.3 | 41.4 / 56.4 | -7.6 / -61.0 / -63.0 | 1.54 / 3.22 / 2.85 |
| 43 | -2.6 / -3.6 / -8.0 | -17.5 / -40.1 / -45.6 | -15.1 / -33.2 / -45.7 | 29.6 / 37.7 | -8.3 / -45.3 / -46.2 | 1.72 / 4.38 / 4.40 |
| 44 | -1.4 / -2.8 / -4.6 | -12.2 / -29.6 / -49.9 | -11.7 / -25.2 / -50.2 | 22.4 / 45.6 | -5.3 / -49.8 / -50.1 | 2.05 / 3.25 / 3.00 |

Lifted 0 of 3. At frame 120 the 8-forward clip is within 2 levels of the 4-forward clip on every seed; at frame 24 it is
7 and 4 levels less dark on seeds 43 and 44 and the same on seed 42. By the look (frames 8 / 24 / 60 / 120 / 180 / 235)
8 forwards are dark from frame 24 to the end on all three seeds, as 4 forwards are; the last frame sits 60.6 / 46.1 / 40.0
levels under the last picture. Reference held (the ginger cat by the look): 3 of 3 at 4 forwards and 3 of 3 at 8. On
seed 44 both arms repaint the wall (a changed scene, not a miss). Still-area flicker stays at 1.5 to 2.6 times the
twin's at 8 forwards.

### Sheet + last picture only, 4 forwards
Beside its plain twin (the fl2v adapter v1.3 with the last picture only, same noise). Last picture 127.4.
| seed | cell vs its own frame 0 at 8 / 24 / 120 | twin, same | last frame vs the last picture: cell / twin | flicker cell / twin | added: mean of frames 60-180 vs the start picture's level, cell / twin | added: frame 120 vs the last picture, cell / twin |
|---|---|---|---|---|---|---|
| 42 | +0.6 / -0.7 / -24.1 | +0.4 / -2.2 / -24.0 | -3.2 / -1.4 | 2.65 / 2.45 | -43.6 / -8.3 | -42.8 / -8.0 |
| 43 | -6.6 / -5.4 / -7.0 | -21.8 / -31.9 / -36.1 | -4.1 / -1.3 | 4.65 / 2.65 | -32.3 / -9.4 | -30.6 / -8.5 |
| 44 | +8.2 / -9.3 / -34.7 | +0.3 / +0.4 / -12.9 | -3.8 / -1.5 | 5.11 / 2.63 | -44.2 / -8.2 | -45.6 / -7.4 |

Shows the fault on 3 of 3 by the look: the scene is dark at frames 60 / 120 / 180 and bright again at frames 235 and
242. The clip climbs back to the last picture's level over the last 40 frames or so (seed 42: 82.5 at frame 200, 101.5
at 216, 122.0 at 232, 124.1 at 240) and meets the last picture within 4.1 levels. Reference held 3 of 3 (the ginger cat
at frames 120 and 180).
The rule's own-frame-0 column does not measure the scene here, and says so: with no start picture frame 0 is not the
scene. The cell opens on the reference sheet itself (seed 42 to frame 24, seed 43 at frame 0) and on a changed,
warm-toned scene on seed 44; the plain twin opens on an invented collage of grey cat faces (seeds 42 and 44 to frame 24,
seed 43 at frame 0), because the prompt describes the sheet. The two added columns are not part of the rule; they set
the middle against the pictures' level, and there the cell is 31 to 46 levels down where the twin is 7 to 9 down.

### Fix for LightX2V + pictures + an anchored picture (the fix line above, updated)
None is known. Ruled out by this job: more forwards on the same recipe (8 forwards over the shift-12 grid leave the
middle as dark), and the start anchor or the pair of anchors as the trigger (a last picture alone darkens the scene as
well). Ruled out before: the colour handling of the picture input (task #1795), other video shifts, a camera-lock
sentence and a flat sheet (task 1543), HiFi4 and fp32 attention accumulation (task 1691), a fault of our device alone
(the authors' code darkens too). The seconds of 8 forwards: not measured.
What the two arms show together: the anchored frame sits at its picture's level and the frames away from it sit 30 to
63 levels lower. With a start anchor the level falls over frames 8 to 40 and stays down; with a last anchor the scene
is dark and rises over the last 40 frames.
Not read, and the next read proposed (no task is started for it here): the same sheet and prompt with no anchored
picture on seeds 42-44, one short device job. No row for it is on record in this folder. Assumption, no record behind
it: if that clip is dark too, the dark level is the recipe's own and an anchor only shows the contrast; if it is
bright, an anchored picture is the trigger and the next read is how the 4-step adapter treats anchored frames. Until
then the working path on record for a reference with start + last pictures is HyperFlow (8 forwards): same sheet,
held 3 of 3, no dark middle (task #1789).

- Not read: VBench, sound (no voice in these cells), the background-stability tool, seconds per clip (none taken by
  order), the authors' hybrid on more seeds, LightX2V with the sheet and no anchored picture.
- Files: `cells-base/fwd-lx-s<seed>.jpg` and `.mp4` (rows: plain twin, 4 forwards, 8 forwards; the jpg holds frames
  0, 8, 24, 60, 120, 180, 235, 242), `cells-base/fwd-lx-last-s<seed>.jpg` and `.mp4` (rows: plain last-only twin, the
  cell), `cells-base/fwd-lx-crops.jpg`; clips, rows and the noise check
  `/home/smarton/fasth3/data/ref-cells-base/out/fwd-lx/` (`st8/`, `last4/`, `lasttw/`, `read/`); scripts and rule
  `tt-project/t1802/`.
