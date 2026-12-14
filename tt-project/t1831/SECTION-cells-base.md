
## Added @@NOW@@ PST (task #1831): LightX2V + sheet + start picture: 8-step arms at shifts 6 / 3, at strength 0.7, with the v1.1 file and with the sparse values forced

luma lines are read on raw clips; the serving host corrects them for users

Box yyz2-d30u08 through its broker under the shared box lock (jobs of at most 600 s, preemptable), tree ltx-rt
b5fe2096ada7 on build a29b7b89691c, the box, tree and build of arms (a), (e) and (w); seeds 42-44, 243 frames at
1344x768, task ref2va on the reference transformer, references = the same sheet + the start picture anchored 'first'
(level 128.5), the prompt and the start noise of arm (a) of task #1810 (noise hashes equal to arm (e)'s on @@NOISE@@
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
- Jobs, one arm per job (12-13 PST): @@JOBS@@

Rule, written before any clip (`tt-project/t1831/RULE-8step.txt`, commit 3fa5634bacce, 20:35 PST): task #1818's rule
unchanged (level = mean luma of a frame, 16-px border left out; middle = mean of frames 60-180; 'level kept': the
middle within 20 of the picture's 128.5; 'reference held': the sheet's ginger cat on screen at one of frames 8 / 24 /
60 / 120 / 180 / 235; 'soft': sharpness at frame 24 or 120 under 0.80 of arm (a)'s) plus one look line: a seed fails
the look when the six frames show a doubled sign or price tag, a repeated product box, sign text with extra letters or
a panel of the reference sheet in the frame. An arm passes with level kept, held and look clean on 3 of 3 and soft on
none. No VBench in this job: the rule is the read.

Answer: @@ANSWER@@

@@TABLE@@

Columns f8, f24, f120 and last are the frame's level minus the picture's 128.5 (luma lines are read on raw clips; the
serving host corrects them for users).

@@READ@@

What serving the passing arm takes, or the next candidate: @@FIX@@

Files: rows and curves `/home/smarton/fasth3/data/ref-8step-arms/out/read/rows.md` and `rows.json`; look pages
`/home/smarton/fasth3/data/ref-8step-arms/out/read/side-<arm>-s<seed>-{1,2}.jpg` (arm (a) | arm (e) | the arm) and
`full-<arm>-s<seed>.jpg`; frames `/home/smarton/fasth3/data/ref-8step-arms/out/<arm>/s<seed>/`; job logs
`/home/smarton/fasth3/data/ref-8step-arms/jobs/`; scripts and the rule `tt-project/t1831/`.
