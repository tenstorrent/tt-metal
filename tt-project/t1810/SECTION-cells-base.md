
## Added 2026-12-13 @@NOW@@ PST (task #1810): LightX2V + sheet + start picture at two brightness levels

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08, tree b5fe2096ada7 on build a29b7b89691c, one device job (t1810-1, 18:06 to 18:09 PST, 143 s, rc 0,
one model load), seeds 42-44, 243 frames at 1344x768, 4 forwards. Sheet (a ginger tabby that is in neither picture),
prompt, recipe (reference transformer + ref2v 4-step adapter v1.0 at strength 1.0, shifts 12 / 3, task ref2va) and
start noise as task #1789's sheet + start clips (sha256 of each noise block equal on every seed, both arms). Two arms
that differ only in the anchored start picture:
(a) the start picture as it is, level 128.5; (b) the same picture dimmed to level 88.0 by one gain of 0.685 on its
coded RGB values, rounded to 8 bits (about 0.40 of the light; brightest coded value 175, nothing clipped).
Levels: full-range luma of the raw frames, the 16-pixel border left out; middle = mean of frames 60-180.
Rule written before any clip: `tt-project/t1810/RULE-twolevel.txt` (commit 04c9cbfc7197, 18:00 PST; copy
`RULE-twolevel.txt` here): per seed 'own level' if the two middles differ by 10 levels or less; 'fixed distance' if
the dimmed clip's middle is 20 or more under its picture and the two distances differ by 10 or less; else 'neither'.

Answer: **own level on 3 of 3 seeds, fixed distance on 0 of 3.** Both arms end at about the same level (middles 68 to
83 with the bright picture, 77 to 80 with the dimmed one), whatever the picture's level. The dimmed picture's clip
does not go dark: it stays 8 to 11 levels under its picture, about what the plain twin does (5 to 8).

| seed | arm | picture | middle | middle - picture | frame 8 | frame 24 | frame 120 | last frame |
|---|---|---|---|---|---|---|---|---|
| 42 | a | 128.5 | 67.6 | -61.0 | -17.8 | -44.8 | -61.5 | -60.6 |
| 42 | b | 88.0 | 76.8 | -11.2 | -10.8 | -13.5 | -11.7 | -11.0 |
| 43 | a | 128.5 | 83.2 | -45.3 | -17.4 | -40.1 | -45.6 | -43.8 |
| 43 | b | 88.0 | 80.1 | -7.9 | -5.6 | -2.9 | -7.4 | -6.6 |
| 44 | a | 128.5 | 78.7 | -49.8 | -12.2 | -29.6 | -49.9 | -42.6 |
| 44 | b | 88.0 | 79.6 | -8.4 | -6.1 | -6.5 | -8.3 | -8.0 |

(frames 8 / 24 / 120 and the last frame are given against the arm's own picture)

| seed | middle (a) | middle (b) | (a) - (b) | verdict by the rule |
|---|---|---|---|---|
| 42 | 67.6 | 76.8 | -9.2 | own level |
| 43 | 83.2 | 80.1 | +3.1 | own level |
| 44 | 78.7 | 79.6 | -0.9 | own level |

Seed 42 passes the rule's line of 10 by 0.8: its bright-picture clip ends 9 levels under its dimmed one.

Luma curve, every 8th frame (levels):
- s42 a: 125 111 99 84 71 65 66 66 66 66 67 67 67 67 67 67 68 68 69 69 69 68 67 70 67 67 67 68 68 68 68
- s42 b: 83 77 76 74 75 75 76 76 76 76 77 77 77 77 76 76 77 78 77 77 77 76 76 76 76 77 76 77 77 77 77
- s43 a: 124 111 102 88 86 85 86 86 86 86 86 86 85 84 84 83 83 82 81 80 81 80 79 84 84 83 83 84 84 85 85
- s43 b: 84 82 84 85 86 85 85 85 85 84 83 83 82 82 81 81 80 78 77 77 77 76 75 79 82 81 81 80 81 81 81
- s44 a: 125 116 110 99 88 83 82 80 80 80 80 80 79 79 79 79 78 78 77 77 77 77 79 78 78 82 82 85 86 86 86
- s44 b: 84 82 82 82 81 80 80 80 81 81 81 80 80 80 80 80 79 78 78 79 78 79 80 79 78 78 78 80 80 80 80

- Frame 0 is about 4 levels under its picture in both arms (a: 124.5 to 124.8; b: 83.4 to 83.9). With the bright
  picture the clip then falls for 32 to 48 frames and stays flat; with the dimmed picture there is no fall.
- Look (the task's own, frames 0 / 8 / 24 / 60 / 120 / 180 / 235, `cells-base/twolevel-lx-grid.jpg`): arm (a) shows
  the bright picture at frames 0 and 8, is dimmer by frame 24 and a darker scene from frame 60. Arm (b) keeps the
  dimmed picture's look from frame 0 to the end. Scene, motion and the cat's timing are the same in both arms. On seed
  44 the sign and the background are repainted from about frame 60 in both arms.
- Reference held: 3 of 3 in each arm. The sheet's ginger cat is in the clip on every seed (seeds 42 and 43: walks in
  by frame 120 and is across the frame at 180; seed 44: in by frame 24).
- Check of the job: arm (a) equals task #1789's sheet + start clips frame for frame (largest whole-frame luma
  difference 0.0), so the dimmed arm is read against the clips on record.
- The level the clips go to (77 to 83 in the middle; 68 on seed 42 with the bright picture) is not the sheet's: the
  sheet's mean is 107.6 with its black parts (28% of its pixels) and 150.3 without them. The sheet-only clip of task
  #1804 sits at 82 to 90.

### What it means for a fix (the fix line above, updated)

The reference recipe on LightX2V (reference transformer + ref2v 4-step adapter) puts the clip at a level of its own,
about 77 to 83 on this prompt and sheet. An anchored picture sets only the frames next to it; the clip leaves the
picture's level over about 40 frames. How far it falls is how far the picture sits above the recipe's level: 45 to 61
levels from 128.5, none to speak of from 88. So the recipe does not darken whatever is anchored, and a fix has to make
the clip keep the picture's level, not make it brighter by a fixed amount.
Limits of this read: one prompt, one sheet, one start picture at two levels. Whether the recipe's level is a constant
or follows the prompt or the sheet is not known. A picture darker than the recipe's level was not run.

What could carry the picture's level, each with its source. None is a known fix:
1. HyperFlow (8 forwards) on the same reference transformer: on record it holds. Same sheet with first + last
   pictures: held 3 of 3, no dark middle, 1.0 to 6.5 levels under its twin (task #1789, rows above in this file).
   This is the working path today, not a fix for LightX2V. It also says the reference transformer can carry an
   anchored picture, so the fall comes with the ref2v 4-step adapter (a conclusion from the two records, not a test).
2. LightX2V's own ref2v 8-step adapter at 8 forwards: never run with an anchored picture. Task #1802's 8 forwards
   used the 4-step file (`tt-project/t1802/RULE-forwards.txt:8`) and did not lift the middle. We hold
   `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors` on blx04 (`/home/smarton/models/lightx2v-h3-turbo/`);
   the authors' Hugging Face repo also lists an 8-step v1.1 that we have not fetched
   (https://huggingface.co/lightx2v/Minimax-h3-Turbo, file list). The authors state no settings for these files.
3. The 4-step adapter at a strength under 1.0: never run (every clip on record is at 1.0). The pipeline takes it as
   `lora_strength` (or `MINIMAX_H3_LORA_STRENGTH` through `create_pipeline`, `weights_minimax_h3.py:156,202-204`).
   Stays at 4 forwards. Risk: soft clips, or the reference no longer held.
4. A stronger anchor (the start picture held on the first latent as `MINIMAX_H3_FIRST_LATENT_HOLD` does for
   start-picture jobs, `policy.py:195-200`, or anchor rows under less noise than 0.999, `packing.py:75`): needs code,
   never run. This job speaks against it: frame 0 is carried in both arms and the clip then goes to the recipe's
   level, so a longer hold would move the fall later, not remove it (a reading, not a test).
5. The start picture also as a plain reference beside the sheet: the record speaks against it. The authors' code with
   both pictures as plain references falls from 117.9 at frame 0 to 77.2 at frame 24 and stays near 75 (task 1296,
   `tt-project/t1542/NOTES.md:27-29`).
6. The reference transformer with no step adapter at full steps (the authors' full recipe): never run with an
   anchored picture. It would say whether the level is the adapter's or the transformer's; it is not a serving recipe.
7. Matching the level on the host after the render (the serving host's correction named in the head line): moves the
   level of the frames, not read here; it would not undo the change of scene seen from frame 60.

The authors' side: their code has no mode for references together with a first or last frame; with references given
it runs as a reference job and ignores the pictures (`tt-project/t1542/NOTES.md:12-17`). The anchored picture beside
a sheet is our tree's own layout (`packing_ref2va.py:315-322,371-377`). Their model card and README say nothing on
references with a first or last frame and nothing on brightness; the README lists the reference adapter as
'Ref2VA Turbo 4-step v0.1' at 4 steps, shift 12 / 3, and its roadmap reads 'Improve the visual quality and
consistency of Ref2VA and FL2VA Turbo' (https://github.com/ModelTC/Minimax-H3-Turbo). A new adapter from the authors
stays possible; none is announced for this.

Fix: none is known. The one job that would test the two candidates that need no code (2 and 3), proposed, not
started here: sheet + start picture as it is (128.5), seeds 42-44, task #1789's noise, two arms beside arm (a) of this
job: (e) the ref2v 8-step adapter v1.0 at 8 forwards, (w) the 4-step adapter at strength 0.7 at 4 forwards. Rule
before any clip: the level is carried on a seed if the middle is within 20 levels of the picture and the sheet's cat
is in the clip, with a sharpness read against arm (a) so that a soft clip is not called a fix. About 4 to 5
box-minutes on blx04 or a lane that has the 8-step file (yyz2-d30u08 does not have it).

- Not read: VBench, sound (no voice in this cell), the background-stability tool, seconds per clip (none taken by
  order), a second prompt or sheet, a picture darker than the recipe's level, a person's look (the look above is the
  task's own).
- Files: `cells-base/twolevel-lx-grid.jpg` (per seed and arm: the start picture and frames 0, 8, 24, 60, 120, 180,
  235)@@CLIPS@@; rows, curves and look frames
  `/home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/` (`read/rows.md`, `read/rows.json`,
  `a/s<seed>/look-f<frame>.jpg`, `b/s<seed>/look-f<frame>.jpg`, `first-dim.png`, `a/results.jsonl`,
  `b/results.jsonl`); raw frames on the box under `/mnt/raid/smarton/fasth3-d30u08/t1810/out/`; job log
  `/home/smarton/fasth3/data/ref-cells-base/jobs/t1810-1.log`; scripts and rule `tt-project/t1810/`.
