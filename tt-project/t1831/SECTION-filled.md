
## Added @@NOW@@ PST (task #1831): LightX2V + sheet + start picture: 8-step arms at shifts 6 / 3, at strength 0.7, with the v1.1 file and with the sparse values forced

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08 through its broker under the shared box lock (jobs of at most 600 s, preemptable), tree ltx-rt
b5fe2096ada7 on build a29b7b89691c, the box, tree and build of arms (a), (e) and (w); seeds 42-44, 243 frames at
1344x768, task ref2va on the reference transformer, references = the same sheet + the start picture anchored 'first'
(level 128.5), the prompt and the start noise of arm (a) of task #1810 (noise hashes equal to arm (e)'s on 12 of 12
clips), MINIMAX_H3_DYNAMIC_LENGTH=0, raw clips, 8 forwards. Arms (a), (e) and (w) are on record (tasks #1810 and #1818)
and were not rendered again; their frames in the look pages are the half-size ones kept on blx04. A first try on
yyz2-d35u02 (build 7521c0d87053) gave no clip: that box had no device weights for the reference transformer, and the
one build job was cut by its 600 s limit while it wrote them (581 s, no device fault).

- Arm (e6): the ref2v 8-step adapter v1.0 (`minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`, 1,383,677,808
  bytes, sha256 9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2) at strength 1.0, video shift 6 /
  audio shift 3 (the shifts the authors' card gives for the fl2v 8-step file; the card states none for the ref2v 8-step
  file, and the ref2v 4-step config has 12 / 3, which arm (e) ran).
- Arm (s7): the same file at lora_strength 0.7, shifts 12 / 3.
- Arm (v11): the ref2v 8-step adapter v1.1 (`minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors`, 1,383,677,808
  bytes, sha256 46c64fc94509489f18dd1f545172e30c8df7d4cc50a30e96744409b4288c937d, public on Hugging Face
  lightx2v/Minimax-h3-Turbo) at strength 1.0, shifts 12 / 3.
- Arm (ep): the v1.0 file at strength 1.0, shifts 12 / 3, with `H3_SOL_ATTN=1`: with MINIMAX_H3_DYNAMIC_LENGTH=0 the
  tree then builds its default sparse schedule, whose values are those of the 'lightx2v-ref' preset (tau 1.0, 2 dense
  steps, 2 dense layers, sinks, pooled). No pipeline change. Arms (e), (e6), (s7) and (v11) ran dense.
- Jobs, one arm per job (12-13 PST): 
  - (e6) `t1831b-e6-1` (broker job 004, over 21:33 PST, exit 0): loaded the device weights arm (e) built, 3 clips.
  - (s7) `t1831b-s7-1` (broker job 006, over 21:48 PST): built the device weights for the v1.0 file at strength 0.7
    and ended with the job script's planned stop code 7, no clip (its log has no error line and its test passed; the
    broker counts the code as a failure). `t1831b-s7-2` (broker job 012, over 22:03 PST, exit 0): 3 clips.
  - (v11) `t1831b-v11-1` (broker job 023, over 22:26 PST, exit 0): built its device weights, 3 clips.
  - (ep) `t1831b-ep-1` (broker job 027, over 22:44 PST, exit 0): 3 clips.
  Every job stayed under its 600 s limit; no device fault.

Rule, written before any clip (`tt-project/t1831/RULE-8step.txt`, commit 3fa5634bacce, 20:35 PST): task #1818's rule
unchanged (level = mean luma of a frame, 16-px border left out; middle = mean of frames 60-180; 'level kept': the
middle within 20 of the picture's 128.5; 'reference held': the sheet's ginger cat on screen at one of frames 8 / 24 /
60 / 120 / 180 / 235; 'soft': sharpness at frame 24 or 120 under 0.80 of arm (a)'s) plus one look line: a seed fails
the look when the six frames show a doubled sign or price tag, a repeated product box, sign text with extra letters or
a panel of the reference sheet in the frame. An arm passes with level kept, held and look clean on 3 of 3 and soft on
none. No VBench in this job: the rule is the read.

Answer: yes. Arm (s7), the 8-step v1.0 file at strength 0.7 with shifts 12 / 3, is the first arm in the
order that passes: level kept 3 of 3, held 3 of 3, look clean 3 of 3, soft on none.

- (e6) shifts 6 / 3, strength 1.0: level kept 3 of 3 | held 3 of 3 | look clean 0 of 3 | middles 119.3 / 119.2 / 120.3: does not pass.
- (s7) strength 0.7, shifts 12 / 3: level kept 3 of 3 | held 3 of 3 | look clean 3 of 3 | middles 118.4 / 119.0 / 119.5: passes.
- (v11) the v1.1 file, strength 1.0: level kept 0 of 3 | held 3 of 3 | look clean 2 of 3 | middles 76.2 / 92.2 / 84.4: does not pass.
- (ep) sparse values forced, strength 1.0: level kept 3 of 3 | held 3 of 3 | look clean 0 of 3 | middles 121.9 / 122.6 / 121.9: does not pass.

On record for the same seeds: arm (a), 4 forwards as served, middles 67.6 / 83.2 / 78.7; arm (e), the 8-step v1.0
file at strength 1.0 with shifts 12 / 3, middles 120.3 / 119.8 / 122.3 with doubled objects.

| seed | arm | middle (f60-180) | middle - picture | f8 | f24 | f120 | last | level kept | reference held | look clean | sharp f24 (of a) | sharp f120 (of a) | soft | noise = arm e's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | a | 67.6 | -61.0 | -17.8 | -44.8 | -61.5 | -60.6 | no | on record | on record | | | | |
| 42 | e | 120.3 | -8.2 | -6.3 | -8.0 | -7.5 | -6.0 | yes | on record | on record | | | | |
| 42 | e6 | 119.3 | -9.2 | -8.4 | -9.3 | -9.1 | -7.7 | yes | yes | no: sign text and price tag doubled at f60; partial second product box at  | 0.163 (1.03) | 0.164 (0.96) | no | yes |
| 42 | s7 | 118.4 | -10.1 | -7.4 | -8.9 | -10.2 | -8.3 | yes | yes | yes | 0.159 (1.00) | 0.163 (0.95) | no | yes |
| 42 | v11 | 76.2 | -52.3 | -25.2 | -54.0 | -52.8 | -6.4 | no | yes | yes | 0.163 (1.03) | 0.161 (0.94) | no | yes |
| 42 | ep | 121.9 | -6.6 | -3.9 | -5.0 | -5.3 | -5.9 | yes | yes | no: sign text doubled at f24-f235 (Gandenddens), price tag doubled at f24- | 0.161 (1.01) | 0.164 (0.95) | no | yes |
| 43 | a | 83.2 | -45.3 | -17.5 | -40.1 | -45.6 | -43.8 | no | on record | on record | | | | |
| 43 | e | 119.8 | -8.7 | -4.6 | -6.5 | -8.2 | -5.8 | yes | on record | on record | | | | |
| 43 | e6 | 119.2 | -9.3 | -7.2 | -8.8 | -9.2 | -6.3 | yes | yes | no: sign text doubled at f24-f60, price tag doubled at f60, box text doubl | 0.165 (1.03) | 0.162 (0.97) | no | yes |
| 43 | s7 | 119.1 | -9.5 | -6.8 | -9.2 | -10.6 | -7.4 | yes | yes | yes | 0.158 (0.99) | 0.160 (0.96) | no | yes |
| 43 | v11 | 92.2 | -36.3 | -14.4 | -34.5 | -37.8 | -29.4 | no | yes | yes | 0.157 (0.98) | 0.163 (0.98) | no | yes |
| 43 | ep | 122.6 | -5.9 | -4.9 | -4.0 | -4.9 | -4.4 | yes | yes | no: sign text doubled at f24-f60 and f180, price tag doubled at f24-f180,  | 0.166 (1.04) | 0.170 (1.02) | no | yes |
| 44 | a | 78.7 | -49.8 | -12.2 | -29.6 | -49.9 | -42.6 | no | on record | on record | | | | |
| 44 | e | 122.3 | -6.2 | -4.3 | -4.9 | -6.7 | +0.7 | yes | on record | on record | | | | |
| 44 | e6 | 120.3 | -8.2 | -7.2 | -8.7 | -8.9 | -1.0 | yes | yes | no: sign text doubled at f24-f60; reference-sheet cat panels in the frame  | 0.160 (1.03) | 0.170 (1.00) | no | yes |
| 44 | s7 | 119.5 | -9.0 | -6.6 | -9.0 | -9.2 | -7.0 | yes | yes | yes | 0.159 (1.02) | 0.164 (0.97) | no | yes |
| 44 | v11 | 84.4 | -44.1 | -10.8 | -19.6 | -43.1 | -16.8 | no | yes | no: reference-sheet cat panel pasted on the sign at f235; the shot cuts to | 0.153 (0.98) | 0.160 (0.95) | no | yes |
| 44 | ep | 121.9 | -6.6 | -3.4 | -3.4 | -8.1 | -3.4 | yes | yes | no: sign text doubled at f24-f60, second product box from f8; reference-sh | 0.162 (1.04) | 0.173 (1.02) | no | yes |

Columns f8, f24, f120 and last are the frame's level minus the picture's 128.5 (luma lines are read on raw clips; the
serving host corrects them for users).

What the six frames show, per arm (read by eye on the full-size frames and the look pages):

- (e6): the authors' fl2v shifts do not remove the doubling. Seed 42: sign text and price tag doubled at f60, part of
  a second product box at the right edge from f24. Seed 43: sign text doubled at f24-f60, price tag doubled at f60,
  box text doubled at f120. Seed 44: sign text doubled at f24-f60, panels of the sheet's cat in the frame at f120,
  f180 and f235.
- (s7): one sign, one price tag and one product box at all six frames on all three seeds, no sheet panel, and the
  sign text is the start picture's. The cat walks in from the left and crosses the table (on screen at f60 and f120
  on all three seeds). One remark: on seed 42 the price tag's first digit is unsteady at f8-f24 (it reads 54, then
  94 as in the picture); that is not a doubled tag and the rule does not count it. Its level sits 9 to 10 under the
  picture, 1 to 3 under arm (e), and its sharpness is 0.95 to 1.02 of arm (a)'s.
- (v11): the v1.1 file at strength 1.0 does not keep the level: the curve falls to 76 by frame 24 on seed 42, like
  arm (a). Its look is clean on seeds 42 and 43; on seed 44 the shot cuts to another camera angle at f60-f180 and a
  panel of the sheet's cat is pasted on the sign at f235.
- (ep): with the sparse values forced the level is the highest of all arms, and the doubling is as strong as arm
  (e)'s: doubled sign text and price tags on all three seeds, a repeated product box on seeds 43 and 44, sheet
  panels in the frame on seed 44 at f120, f180 and f235.

What the look points to: the doubling goes with the v1.0 adapter at full strength at 8 forwards. Arms (e), (e6) and
(ep) all ran it at 1.0 and all double; neither the shifts nor the attention schedule changes that. At strength 0.7
the doubling is gone and the level stays. Whether the v1.1 file's clean look at 1.0 comes with its dark level, as in
arm (a), was not tested apart.

Limits of this read: one scene (one sheet, one start picture), three seeds, a start picture only (no last picture),
frames read by eye at six points. No VBench, no background-stability measure and no seconds were read.

What serving the passing arm takes, or the next candidate: arm (s7). Nothing was sent to the serving project by this task.

- File: `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`, 1,383,677,808 bytes, sha256
  9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2, public on Hugging Face
  lightx2v/Minimax-h3-Turbo (the file arm (e) used).
- Forwards: 8 (`num_inference_steps=9`), against 4 as served.
- Shifts: video 12 / audio 3. Strength: `lora_strength=0.7`.
- As the read ran it: `MiniMaxH3TurboPipeline.create_pipeline(lora_path=<file>, lora_strength=0.7, video_shift=12.0,
  audio_shift=3.0)`, task ref2va on the reference transformer, references = the sheet + the start picture anchored
  'first', dense attention (`H3_SOL_ATTN` unset), MINIMAX_H3_DYNAMIC_LENGTH=0, tree ltx-rt b5fe2096ada7. No pipeline
  change was needed.
- Device weights: a box builds them once for the file at this strength (cache entry
  `transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16_9bac880b1a5d_x0.7`); here that took
  one job of its own under the 600 s limit, and the clips came from a second job.
- Still owed before it is served, none of it run here: the same read with first + last pictures and on a second
  scene, the background-stability and VBench rows against arm (a), and the seconds per clip of 8 forwards against 4.

Files: rows and curves `/home/smarton/fasth3/data/ref-8step-arms/out/read/rows.md` and `rows.json`; look pages
`/home/smarton/fasth3/data/ref-8step-arms/out/read/side-<arm>-s<seed>-{1,2}.jpg` (arm (a) | arm (e) | the arm) and
`full-<arm>-s<seed>.jpg`; frames `/home/smarton/fasth3/data/ref-8step-arms/out/<arm>/s<seed>/`; job logs
`/home/smarton/fasth3/data/ref-8step-arms/jobs/`; scripts and the rule `tt-project/t1831/`.
