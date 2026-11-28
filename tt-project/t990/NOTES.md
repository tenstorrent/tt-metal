# t990 notes (background stability sheet, user msg 1532)

State at 14:46 PST 11-28 (run 3551; newest, wins over the block below where they differ):
- after990 ended 14:41 PST (rc 0): job 203's rows are scored, the sheet and table.md / table.json are rebuilt with the
  final sheet990.py. No pair says 'needs a look'. Final (13 cells, all pass): sol-mystic-i2v-8, sol-mystic-r2v-8,
  sol-eros-10s, sol-hf-text, sol-hf-image-6s, sol-lx-text, sol-lx-image-d1, sol-lx-ref, lowres-v1t-10s-4, sol-eros-6s,
  lowres-b7-6s-4, lowres-hf-10s-8, lowres-v1t-10s-4-first3. Defaults (a)-(f) pass; served sol-eros-6s,
  lowres-b7-6s-4, lowres-hf-10s-8 pass. Not final ('needs a render' = not shown): lowres-hf-6s-8 (served) and
  stepcache-h3-6s-text (default g). base-h3-reference: 1 clip of ours (job 194) plus sulphur's three 10 s clips.
- chain990c still runs (state/runs/3545/chain990c.{log,rc}): job 207 (ch6) queued at 14:45 PST behind sulphur's 204
  (running, 25 min cap), t979's 205 and sulphur's 206; cb6 is submitted after it.
- Detached `after990d` (script t990/after990c.sh; log and rc state/runs/3551/after990d.{log,rc}) waits for
  chain990c.rc (at most 150 min, to 17:15 PST), then cells990.py, score990.sh, base clips alone, flag3 own-mask
  re-score, look990.py pictures for every pair of the t990-cam-t2v-6s groups, sheet. Ends "after990c finished".
  (A first start named after990c was stopped by its process group at once and restarted with --results.)
- Device use so far: 4 blx04 jobs (190, 194, 199, 203), about 25 box-minutes; 2 more queued (at most 20 minutes).
Next step at the wake (after990d.rc exists):
1. `tail -8 state/runs/3551/after990d.log; cat t990/chain990c.results; grep -E "lowres-hf-6s-8|stepcache|sol-hf-text" /home/smarton/fasth3/data/t990/table.md | cut -c1-700`
   (a failed chain job: last 20 lines and first error line of data/t990/out/batch-<label>/run.log before a cause).
2. View look.<label>.jpg / kymo.<label>.jpg in the sheet's img folder for every flagged pair of the two cells (and
   the worst pair of each cell anyway), record in eye.json, rebuild the sheet (STATUS first).
3. Final table = section 2. `ttp obligation receipt o207`, tp-commit, result.json `done` with the chat message; a
   fail names the entry to remove (table.json `remove`).

State at 14:36 PST 11-28 (run 3545; acts on the 13:50 PST update and the 14:20 PST update, which wins where they differ):
- Sheet /home/smarton/fasth3/private/background-stability/index.html (built by `t990/sheet990.py`; tables also in
  /home/smarton/fasth3/data/t990/table.md and table.json), TOOL line beside it (v2). Measure: top of `t990/bgstab.py`.
  The sheet and table.json are still the provisional ones of 13:21 PST: not rebuilt while after990 runs. after990's
  last steps build it with the new sheet990.py (swapped in 14:33 PST).
- 14:20 PST update (user msg 1552 through the coordinator): no render with the enhanced prompt; the cause of the
  fixture-4 background points at the Mystic weights (Turbo with the MysticXXX LoRA fused at 0.75; the user's chat
  agent tests a re-fuse at 0.45), by the chat agent's runs, not ours; no root-cause follow-up from this task. Mystic
  cells are Sol against dense on the weights as they are, labelled for the 0.75 fuse. One line on the motion clause.
  Final table by about 15:30 PST; a cell whose render is still queued at 15:00 PST is 'needs a render' and the
  hand-off waits on that job's rc.
- Motion clause (sulphur's ltx-server `ltx_server/h3.py`, `MOTION_CLAUSE`, `pipeline_prompt`): this task's Mystic
  renders (jobs 190, 199, 203) sent the fixture prompt as written, without it (no fixture prompt holds "never
  static"; drive_t990.py adds nothing). Serving would add it to all six fixture prompts on reference jobs (none
  matches its skip patterns). The camera cases (cases-cam.json) name a camera move themselves.
- sheet990.py as of 14:33 PST: verdict = measure plus look (a flagged pair without a look: 'needs a look', not
  final; a cell-level eye.json entry "stable" answers a mean over the line; the mean rule needs 5 pairs); section 2
  starts with the paragraph on the 12:39 and 13:21 PST tables and lists (a)-(g) and each served default with pass /
  fail / not shown and the entry to remove for a fail; section 3 has static share, absolute px and look thumbnails;
  the header lists final and not-final verdicts; section 1 has the settings list and the 0.75-fuse attribution.
  `T990_SHEET_TEST=<folder>` builds a trial copy there. cells990.py has the camera groups `t990-cam-t2v-6s` for
  lowres-hf-6s-8 (dense, lowres), sol-hf-text (lowres, default: Sol on top of low-res) and stepcache-h3-6s-text
  (full, default).
- Device jobs on blx04: 190 (m6, 412.6 s, exit 0), 194 (b6, 487.9 s, exit 7: 1 base clip; the 380 s load was a
  one-time cache write of the base ref2va weights), 199 (s6, 230.6 s, exit 0), 203 (m10, ran 14:28-14:34 PST, exit
  0, all 16 clips), 207 (ch6, submitted 14:35 PST behind sulphur's 204 and 206 and t979's 205; cb6 follows it).
  Chain logs/rc: state/runs/3527/chain990{a,b}.{log,rc}, state/runs/3545/chain990c.{log,rc}.
- Job 203, Mystic 8 steps 10 s (steady clips, fasth3_ab.py table): start frame dense 17.28 s (1 clip), Sol 14.74 s
  (2 clips); reference dense 17.44 s, Sol 14.64 s. Forwards 8 x 1813 ms dense; Sol 3 x 1811 + 5 x 1298 ms.
  Reconcile (fasth3-reconcile): forwards + set-up -2.65 s, clip -2.54 s (start frame) and -2.81 s (reference); the
  +0.10 / -0.16 s rest is encoder and decode time of single clips.
- Look at job 203's fixture-4 clips (contact sheets /tmp/t990p/m10/, not on the sheet): start frame, seeds 42 and
  43: dense and Sol both push in and swap the wall behind the counter for plant shelves, the same way; reference,
  seed 42: still camera, store aisle steady in both. Nothing Sol adds.
- Detached `after990` (t990/after990.sh; log state/runs/3527/after990.log, rc after990.rc) waits for chain990a (job
  203), then cells990.py, score990.sh, base rows, sheet, flag2 own-mask re-score, sheet. Ends "after990 finished".
- Update item 1 and 3 (looks): done for all 15 flagged pairs of the 13:21 PST table, recorded in t990/eye.json (21
  entries; pictures look./crop./kymo.<label>.jpg in the sheet's img folder, made by `t990/look990.py <label>...`).
  None shows background motion the dense clip of the same seed lacks. sol-eros-6s: mean 1.11x over 32 pairs =
  0.253 -> 0.280 px a frame (+0.03 px), worst 4 pairs not visible. lowres-b7-6s-4: 1.35x over 6 pairs = 0.093 ->
  0.121 px a frame (+0.03 px), another shot per seed, backgrounds rigid, not visible. Cell-level entries
  `sol-eros-6s` and `lowres-b7-6s-4` in eye.json carry these calls: sheet990.py does not read cell-level "stable"
  yet (next step 3).
- Update item 5 (case 4 start frame, Chili's record /home/smarton/chili-clips/ex4-i2v-6s_42.job.json against our
  Mystic 8-step render): differs: prompt enhancement (Chili on, ours none), model and recipe (Chili tier "chili",
  ours 10Eros-Max Mystic v1tm). Same: prompt text sent (1215 chars), seed 42, first frame, 6 s / 158 frames, 24 fps,
  1344x768 (Chili's label "768P"), 8 forwards (Chili steps 9, chili_nfe 8). Not in Chili's record: sampler, shifts,
  guidance, negative prompt, and the enhanced prompt text. No render with an enhanced prompt (14:20 PST update).
  Ours: Euler flow-match, video shift 12 / audio shift 3, no guidance, no negative prompt.
- Update item 6: no queued or earlier job renders camera-motion pairs for lowres-hf-6s-8 or stepcache-h3-6s-text
  (t940's camera check is Mystic Full, t932 Non-Turbo, t884/t927 clips have a still camera). Added labels to
  run990.sh and a t2va/LoRA path to drive_t990.py (commit 8ca11d42e08) and launched chain990c from run 3545
  (state/runs/3545/chain990c.{log,rc}; t990/chain990c.{state,results,done}):
  - ch6: HyperFlow 6 s text, 8 steps, t2va turbo pipeline as t884 ran it, cases t990/cases-cam.json (t940's pan
    cam1 and tracking cam2 prompts, seeds 0-5): arms dense (H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0), lowres
    (H3_SOL_ATTN=0 alone: what blx04 serves today), then default (no switch: low-res and Sol, the tip).
    Clips: data/t990/out/hf-t2v-6s-8/{dense,lowres,default}_cam?_s?.mp4.
  - cb6: base H3 6 s text, 50 steps, untraced as t927 ran it: arms full (MINIMAX_H3_STEP_CACHE=0) and default (no
    switch: step cache 0.06276). About 3 pairs fit one job. Clips: data/t990/out/base-t2v-6s-49/{full,default}_cam?_s?.mp4.
  Two jobs because one 600 s job cannot hold both model loads and a pan plus a tracking pair of the base model
  (92 s a pair). With them: 6 jobs (limit 8).

Next step (once state/runs/3527/after990.rc exists; if job 203's rows are missing because after990 gave up at
14:51 PST, run `nice -n 19 $PY t990/cells990.py` and `harness/bin/fasth3-cpu bash t990/score990.sh` first):
1. `tail -5 state/runs/3527/after990.log; cut -c1-420 /home/smarton/fasth3/data/t990/table.md; cat t990/chain990c.results`
   (a failed chain job: last 20 lines and first error line of out/batch-<label>/run.log before naming a cause).
2. Cells that say 'needs a look': `look990.py <label>...` for the flagged pairs, view, record in eye.json, rebuild
   the sheet (command at the top of sheet990.py; write the status line to data/t990/STATUS first).
3. When chain990c's clips are there (state/runs/3545/chain990c.rc): cells990.py, score990.sh through fasth3-cpu,
   look at every flagged pair, record, rebuild. Until then lowres-hf-6s-8 and stepcache-h3-6s-text (default g) are
   'needs a render' = "not shown".
4. Final table = section 2 of the sheet (table.md's first block). `ttp obligation receipt o207`, tp-commit,
   result.json with the message for the user's chat.
Clip seconds of the Mystic 6 s cells: dense from job 190, Sol from job 199 (two jobs: say so).

Findings that hold (details on the sheet, sections 1, 5, 6):
- Fixture 4 start frame: our Mystic 8-step clips replace the background behind the counter in dense too (served
  dense, served Sol, tip dense seeds 42 and 43): static share 0.08-0.12 against Chili 0.61, base H3 0.73, Turbo-8
  0.59-0.70. Not Sol, not low-res. Mystic reference job on the same fixture: still camera, share 0.63-0.67.
- Low-res first steps never run on start-frame or reference jobs (`_denoise_lowres`), text jobs only.
- 10Eros-Max (Turbo, Mystic) Sol default holds only on a t2va-task pipeline; on a ref2va pipeline the default is
  dense (job 190: default clips byte-identical to dense). Which task sulphur's workers build: not verified.
- On text jobs the low-res arm renders another layout from the same seed: own-mask ratio is the one to read.
- The own-mask ratio is noisy on same-layout Sol pairs when the fit lands on another plane or fails on a fast
  push-in; the dense-mask ratio sits a little above 1 for any clip that differs. Hence measure plus a look.

## 15:36 PST 11-28: final (run 3554)
- chain990c: job 207 (HyperFlow 6 s camera pairs) completed; job 209 (base H3 6 s camera pairs) rendered 3 of 4
  pairs, pytest passed, the driver's own time guard stopped before the 4th pair (chain exit 7 = not all clips; no fault).
- after990d scored both. stepcache-h3-6s-text: 1.01x over 3 camera pairs, no flag: stable like dense.
  lowres-hf-6s-8: 1.79x over 6 pairs (0.125 -> 0.269 px a frame; line 1.34), worst 3 pairs looked at (line scans:
  straight parallel lines in both arms, another shot from the same seed): stable like dense, first-pass miss
  reported. Looks in eye.json (3 pair entries + the cell entry).
- All 15 cells final; no table entry to remove. Nothing left to render or score.
