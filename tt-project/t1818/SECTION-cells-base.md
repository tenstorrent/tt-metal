
## Added 2026-12-13 @@NOW@@ PST (task #1818): LightX2V + sheet + start picture: the 8-step file at 8 forwards, and the 4-step file at strength 0.7

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08, tree b5fe2096ada7 on build a29b7b89691c, seeds 42-44, 243 frames at 1344x768, task ref2va on the
reference transformer, references = the same sheet + the start picture anchored 'first' (level 128.5), the prompt and
the start noise of arm (a) of task #1810 (noise hashes equal on all six clips), MINIMAX_H3_DYNAMIC_LENGTH=0, raw clips.
Arm (a) is task #1810's own clips (ref2v 4-step adapter v1.0 at strength 1.0, 4 forwards); it was not rendered again.

- Arm (e): LightX2V's ref2v 8-step adapter v1.0 (`minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`,
  1,383,677,808 bytes, sha256 9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2, public on Hugging
  Face lightx2v/Minimax-h3-Turbo) at strength 1.0, 8 forwards, video shift 12 / audio shift 3. The tree has a
  sparse-attention preset only for the two 4-step files, so arm (e) ran without one (arms (a) and (w) run
  'lightx2v-ref'); this job does not separate that difference from the adapter.
- Arm (w): the ref2v 4-step adapter v1.0 (sha256 e470d3043fb3...) at lora_strength 0.7, 4 forwards, shifts 12 / 3,
  preset 'lightx2v-ref'. The strength scales the whole adapter (312 targets merged at 0.7, no part kept at 1.0).
- Jobs, one arm per job (12-13 PST): t1818-w-1 19:16 to 19:24, rc 0; t1818-e-1 19:33 to 19:39, stopped by its own
  time guard with no clip (the first build of the 8-step file's device weights took the job's time; no error line);
  t1818-e-2 19:41 to 19:43, rc 0, the three clips of arm (e).

Rule, written before any clip (`tt-project/t1818/RULE-carry.txt`, commit 4df567f50f9f, 18:53 PST): level = mean luma
of a frame, 16-px border left out; middle = mean of frames 60-180. 'Level kept': the middle is within 20 of the
picture's 128.5. 'Reference held': the sheet's ginger cat is on screen, by the look at frames 8 / 24 / 60 / 120 / 180 /
235. 'Carried' = both. 'Soft': sharpness at frame 24 or 120 under 0.80 of arm (a)'s. An arm carries the level with
carried 3 of 3. No VBench in this job: the rule is the read.

Answer: the 8-step file at 8 forwards keeps the picture's level on 3 of 3 seeds (6 to 9 under the picture, where arm
(a) is 45 to 61 under), holds the cat 3 of 3 and is not soft. But its clips show doubled objects on 3 of 3 seeds and,
on seed 44, panels of the reference sheet pasted into the frame, so it is not ready to serve as run. The 4-step file at
strength 0.7 keeps the level on 1 of 3 seeds and is clean in look. Still no fix that can be served is known; the
8-step file is the first candidate that keeps the level.

| seed | arm | middle (f60-180) | middle - picture | f8 | f24 | f120 | last | level kept | reference held | sharp f24 (of a) | sharp f120 (of a) | soft | carried |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | a | 67.5 | -61.0 | -17.8 | -44.8 | -61.5 | -60.6 | no | (task #1810: cat in clip) | 0.159 | 0.171 | | |
| 42 | e | 120.3 | -8.2 | -6.3 | -8.0 | -7.5 | -6.0 | yes | yes | 0.166 (1.04) | 0.170 (0.99) | no | yes |
| 42 | w | 118.8 | -9.7 | -9.5 | -10.3 | -10.3 | -8.1 | yes | yes | 0.152 (0.96) | 0.155 (0.90) | no | yes |
| 43 | a | 83.2 | -45.4 | -17.5 | -40.1 | -45.6 | -43.8 | no | (task #1810: cat in clip) | 0.160 | 0.167 | | |
| 43 | e | 119.8 | -8.7 | -4.6 | -6.5 | -8.2 | -5.8 | yes | yes | 0.158 (0.99) | 0.164 (0.98) | no | yes |
| 43 | w | 94.2 | -34.3 | -12.8 | -26.5 | -35.3 | -31.1 | no | yes | 0.158 (0.98) | 0.168 (1.01) | no | no |
| 44 | a | 78.7 | -49.8 | -12.2 | -29.6 | -49.9 | -42.7 | no | (task #1810: cat in clip) | 0.156 | 0.169 | | |
| 44 | e | 122.3 | -6.2 | -4.4 | -4.9 | -6.7 | +0.7 | yes | yes | 0.167 (1.07) | 0.169 (1.00) | no | yes |
| 44 | w | 94.6 | -33.9 | -7.6 | -10.5 | -34.8 | -9.8 | no | yes | 0.153 (0.98) | 0.158 (0.93) | no | no |

Columns f8, f24, f120 and last are the frame's level minus the picture's 128.5 (luma lines are read on raw clips; the
serving host corrects them for users).

- By the rule: arm (e) level kept 3 of 3, reference held 3 of 3, carried 3 of 3, soft 0 of 3. Arm (w) level kept 1 of
  3, reference held 3 of 3, carried 1 of 3, soft 0 of 3.
- Level over the clip, every 8th frame (raw clips): arm (e) stays between 118 and 129 on all three seeds. Arm (w): seed
  42 flat at 118-120; seed 43 falls from 125 to 89-99 by frame 40 and stays; seed 44 holds 118-124 to frame 24, sits
  at 87-101 from frame 32 to 176, and is back at 119 from frame 200. Full curves in `read/rows.md`.
- The look, three arms side by side at frames 24 / 60 / 120 / 180 (the rule has no line for this; the verdict line of
  the task counts visible artifacts as a fail). Arm (a): dark, one sign, one box. Arm (e), 3 of 3 seeds with artifacts:
  seed 42 a ghost second copy of the shop sign, the price tag, the hose reel and the rabbit at frames 24-60, and the
  product box three times; seed 43 the sign's text grows letters ('Greenfielddd', 'Home & Gandenen'), a second price
  tag and a second product box; seed 44 a ghost second sign and price tag at frame 24, and from frame 120 two panels
  of the reference sheet (cat photos on grey) pasted as rectangles into the top of the picture (frames 120, 180, 235).
  Arm (w): clean on 3 of 3 (one sign, one box).
- Added read, no part of the rule: level of the right half of the frame at frames 0 / 24 / 60 / 120 / 180. Arm (w)
  seed 43: 130 / 106 / 99 / 99 / 89, so the scene itself dims, as in arm (a). Arm (w) seed 44: 130 / 126 / 123 / 120 /
  127: the wall and sign stay at level, and the low middle of that clip is the hedgehog's dark back filling the left
  third of the frame from frame 60 to 180 (content, not a dimmed scene). By the rule it still counts as not kept.

Fix: still none that can be served. Of the two candidates that need no code:
- The 8-step file at 8 forwards carries the level by the rule (3 of 3) and fails the look (doubled objects 3 of 3,
  sheet panels in the frame on 1 of 3). It is a candidate, not a fix as run.
- The 4-step file at strength 0.7 does not carry the level (1 of 3 by the rule; seed 44's miss is content, seed 43's
  is a real dimming).

What serving arm (e) would take, from records only (no timing was taken here, by order):
- The file above, fetched once per box (public, no token), loaded in place of the 4-step ref2v file for reference
  requests that carry a start picture; 8 forwards instead of 4; shifts 12 / 3 as run here; no sparse preset exists
  in the tree for it. No code change was needed to run it. Each box builds the file's device weights once.
- Seconds for 8 forwards on LightX2V with references: none on record (task #1802: 'The seconds of 8 forwards: not
  measured'). Nearest records in this table: LightX2V + first + last + a video clip as reference at 4 forwards, 21.55 s
  on the device, of which 17.02 s are the 4 forwards (task #1785); HyperFlow + first + last + a voice at 8 forwards,
  23.22 s. Eight forwards with references would be about twice the 4-forward part: an estimate, not measured.
- Before any of that: a job that says whether the doubled objects and the pasted sheet panels go away.

Next job, proposed, not started: the same cell and seeds with (1) the 8-step file at video shift 6 / audio 3 (the
authors' setting for their fl2v 8-step file; they state none for ref2v 8-step), (2) the ref2v 8-step v1.1 768p file
that is upstream (not fetched here), (3) the 8-step file with the 'lightx2v-ref' sparse preset forced, to see whether
the artifacts follow the missing preset; with a look line for doubled sign text, repeated boxes and sheet panels in
the frame written into the rule before any clip.

- Differences from the order: one arm per job, not one job with two model loads (the box's 600 s limit); arm (e)
  without a sparse preset; shifts 12 / 3 on arm (e) because the authors state none for this file.
- Model card and sources: Hugging Face lightx2v/Minimax-h3-Turbo and github.com/ModelTC/Minimax-H3-Turbo read. They
  give ref2v 4-step: shifts 12 / 3 at strength 1.0 (arm (a) as we run it; arm (w) lowers the strength on purpose);
  fl2v 8-step v1.0 768p: '8 NFE, video shift 6, audio shift 3'; nothing for the ref2v 8-step v1.0 file; LightX2V's own
  8-step configs use 12 / 3. The authors' code has no mode for references together with a first or last picture: the
  anchored picture beside a sheet is our tree's own layout, so no card recipe exists for this cell.
- Not read: VBench, sound, the background-stability tool, seconds per clip (none taken by order), a second prompt or
  sheet, a person's look (the look above is the task's own).
- Files: `cells-base/carry-lx-grid.jpg` (per seed and arm: frames 0, 8, 24, 60, 120, 180, 235),
  `cells-base/carry-lx-side-s<seed>.jpg` (arms a | e | w side by side at frames 24 / 60 / 120 / 180)@@CLIPS@@; rows, curves
  and look frames `/home/smarton/fasth3/data/ref-cells-base/out/carry-lx/` (`read/rows.md`, `read/rows.json`,
  `e/s<seed>/look-f<frame>.jpg`, `w/s<seed>/look-f<frame>.jpg`, `setup.jsonl`); raw frames on the box under
  `/mnt/raid/smarton/fasth3-d30u08/t1818/out/`; job logs `/home/smarton/fasth3/data/ref-cells-base/out/carry-lx/run-*.log`;
  scripts, rule and look notes `tt-project/t1818/` (`held.json`).
