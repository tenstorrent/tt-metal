# task #1140 notes (Sulphur 3 on H3) — state of 09:32 PST 2026-12-02 (newest section at the end)

Read this first on a wake. Drivers: `/home/smarton/fasth3/tt-metal/tt-project/t1140/` (D). Data: `/home/smarton/fasth3/data/t1140` (R).
Results: `/home/smarton/fasth3/private/sulphur3/` (clips/, pages/index.html, TABLE.txt, RULE.txt: never rewritten).

## A wake's first step (model-free)

    bash /home/smarton/fasth3/tt-metal/tt-project/t1140/tell1140.sh

It sends each new clip's path (note + notify; the notify goes out when the run ends, so end the run soon), notes the
disk freed by the cleaner, and prints `JUDGE ...` lines.
- No JUDGE line: hand off `waiting`, `wake_tier` light, `retry_when`
  `bash /home/smarton/fasth3/tt-metal/tt-project/t1140/tell1140.sh --probe`, and put the TOLD lines in `message`.
- A JUDGE line at light tier: hand off `waiting` with `wake_tier` standard, `retry_after_s` 0, same `retry_when`.
- A JUDGE line at standard tier: do it (below), then `touch R/told/<marker>` (JUDGED-A, JUDGED-BC, JUDGED-land,
  JUDGED-build, JUDGED-safety, FAIL-<chain>); reset `R/told/DEADLINE` (an epoch) when it fired.
- o425: `ttp obligation progress o425 "<evidence>"` every 2 h (last: see the end of this file); the final
  `ttp obligation receipt o425 "<evidence>"` once the main leg and the adapter rows are on the checked page.

## The switches of each leg (spec update of user message 2483; done 07:35 PST, run 4181)

- Read from the job records, not typed: `python3 -I D/switch1140.py --all` (the page writes it to
  /home/smarton/fasth3/private/sulphur3/SWITCHES.txt). Sources per clip: the `load_switches=` line run1140.sh prints
  into /var/log/tt-device-broker/<date>_<job>.log, the job's load record in R/out/<label>/setup.jsonl (`switches`),
  the clip record's built attention fidelity. The clip record's `load_env` lists only 3 of the 7 load switches: that
  is what was misread. New clip records carry `load_switches` (drive_t1140.py; post1140.py keeps it in index.jsonl).
- Leg d (jobs 140 alley seed 6, 142 hedgehog seed 44, label s3.d): all four ComfyUI-layout speed defaults off at load
  (MINIMAX_H3_AGMM_MODE=accurate; MINIMAX_H3_QKV_MM_FIDELITY, MINIMAX_H3_FF_UP_MM_FIDELITY and
  MINIMAX_H3_SDPA_MM_FIDELITY = hifi4, main's precision, stricter than the hifi2 the update named), also
  MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0, H3_VAE_DECODER_MM_FIDELITY=HiFi4; on the request
  H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0; attention built MathFidelity.HiFi4. Logs: 2026-12-02_111731_140.log,
  2026-12-02_111752_142.log.
- Leg a (jobs 154, 156, label s3): none of the four set, so they are on; built MathFidelity.LoFi; the log line is
  empty (2026-12-02_122234_154.log, 2026-12-02_122734_156.log). Leg e (job 163): tt-metal main, no switch set.
- Decision: the two cells of leg d are NOT rendered again (the same arm would come out); the clean baseline is
  clips/s3-alley-10-f49-d-s6.mp4 and clips/s3-ex4s-10-f49-d-s44.mp4. Said in the ack note, the notify (07:33 PST,
  goes out when run 4181 ends) and run 4181's message. If the user wants hifi2 instead of hifi4 on the three matmuls,
  that is a new arm (run1140.sh variant), not this one.
- Waiting jobs 175, 176 (label s3.d) and 185 (s3hf.d) carry the same seven load switches (their commands read with
  `tt-device-mcp status -j <id>`); s3lx.d too.
- Root commit 6e0da96342ed (fasth3-opt): switch1140.py (new), page1140.py (titles and facts from switch1140.py,
  SWITCHES.txt), post1140.py, drive_t1140.py, tell1140.sh (the notify's label), seen1140.json. chain1140.sh is
  unchanged: running chains hold their typed arm words in memory (true for label .d).

## What is running detached (state of 07:40 PST)

- blx04's line at 07:34 PST: running 173 (task #1124); waiting 175 (ours, first), 176 (ours, second), 177, 183, 184,
  185 (ours, sixth), 187.
- Under run 4168 (`ttp detach --list`): chain `s3lx` (LightX2V: job 167 converted, its render step s3lx.2 waits at the
  submit gate), chain `s3sw` (cut check: seeds 42 and 43, job 175: it converts the s3.d weights again and keeps seed
  42; it ends 16 by plan), `seq1140b` (D/seq1140b.sh, log D/seq.log), `clean1140`. `s3mw` ended 0 (job 163 kept both
  of main's clips; `s3me` not needed).
- Started by seq1140b: chain `s3sr` (seeds 42, 43 and `ex4so` seed 44, job 176 in the line, at most 3 jobs, log
  D/s3sr.out) and chain `s3hf` (HyperFlow: job 185 since 07:19 PST, plan ex4s-10-f8-d-s44,c4-10-f8-d-s42, log
  D/s3hf.out).
- Under run 4159: `land1140` started chain `s3ln` on the landing head e73131f2687c (Sulphur 3 + LightX2V at the
  tree's defaults; pushes nothing): refused by the submit gate, retrying each minute.
- blx04's submit gate lets 8 FastH3 jobs wait and 3 of one task run or wait; a refused chain retries each minute and
  keeps its ticket (oldest first).

## JUDGE A: done 06:43 PST (marker R/told/JUDGED-A)

Three legs of one start noise at 49 forwards, read from stills, crops and difference frames (nobody watched motion).
Page and TABLE.txt rebuilt with 12 clips; texts in D/seen1140.json; root commit 43cea912c5b3 (page1140.py,
seen1140.json). Legs sheets: /home/smarton/fasth3/private/sulphur3/look/legs-{ex4s,alley}-10-f49-{d,a}-e.jpg.
- Hedgehog (seed 44): tt-metal main follows the start picture (windows 0.131 / 0.12 grey levels a frame, luma fit
  0.864 x + 13.6) and cuts at frame 114 (4.75 s), the same frame as our speed-defaults-off leg (tree defaults: 104).
  So the cut is Sulphur 3's with this prompt and seed, not our tree's. Before the cut main against speed defaults
  off: 45.9 dB at frame 0, 25-27 dB at frames 8-60 (only the animals differ); after it about 14 dB.
- Alley (text, seed 6): the three legs show the same subject, colours and camera move with differing details from
  frame 0 (12 dB main vs d, 14 dB main vs a, 12 dB d vs a). RULE.txt's wrong-model line is not met. The face is small
  and smeared in all three, softest on main (521 against 727 and 824; base H3 front door 1236.5).
- page1140.py now maps main's `ex4s` to the `ex4` row and gives the cut check's clips rows of their own
  (`ex4s42-full`, `ex4s43-full`, `ex4o-full`); the alley crops take a face position per clip (ALLEY map).
- The note and the o425 progress text of this step say 06:47 / 06:48 PST; the records' own time is 06:43 PST.

## The cut check (spec update s3-cut-seeds; o425 milestone s3-cut-seeds, due 09:00 PST)

- Finding to test: `s3-ex4s-10-f49-d-s44` cuts at 4.75 s (frame 114) to a closer shot; the tree-defaults leg at 4.33 s.
- Clips ordered: `s3-ex4s-10-f49-d-s42`, `-s43` (same cell, other seeds), `s3-ex4so-10-f49-d-s44` (same seed, frame and
  start noise, prompt in base H3's format), `s3h-ex4s-10-f49-e-s44` (tt-metal main).
- Scene detector as a script: `fasth3-cpu python -I D/cut1140.py <clip> /home/smarton/fasth3/private/sulphur3/pages/cut`
  (page1140.py's rule; prints the cut time or none, the two still windows up to the cut, two stills). tell1140.sh runs
  it on each new clip, puts its line in the clip's note and notify, keeps it in R/cut/<clip>.txt and records o425
  progress with it.
- Prompt format (sent 06:22 PST): the case prompt `ex4` is one free-prose paragraph (1215 characters, sha256
  f5588a0c87f7, from chat-int's mode_matrix_inputs/ex4/prompt.txt), no shot markers or fields. Sulphur 3's card
  (R/s3-card/README.md, 1756 bytes) names no format: "run it like any regular MiniMax H3 model". Base H3's format:
  Hugging Face MiniMaxAI/MiniMax-H3, docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md (copy R/h3-guides/docs/, sha256
  2cfebc096a6e0837), sections 2.1, 2.2, 4.2-4.7; the card's two-shot example writes "[Shot 2] At 00:04.500, the camera
  cuts to a close-up". Case `ex4o` (D/case1140o.py; 1597 characters, sha256 bea0c4187677): first-frame line, the prose
  under `integrated_multimodal_description: [Shot 1]`, speech as (S1)/(S2) in <d>[English] ...</d>,
  `overall_soundscape:` one sentence, `non_diegetic_music: N/A`.
- `JUDGE cut`: DONE 08:04 PST (run 4192; `R/told/JUDGED-cut`; milestone s3-cut-seeds receipt filed 08:04 PST; note
  and notify 08:03 PST; root commit 326dc77b0efb holds the texts in D/seen1140.json; page rebuilt, 15 clips). Read
  from strips and stills (pages/cut/<clip>-fNNN.jpg), nobody watched motion:
  - seed 42 (job 175): no cut; a slow push-in for the whole clip (sign cropped by frame 60, more by 180), so its
    windows 3.2 / 2.7 measure the camera (17 % still pixels); sharpness 0.74-1.02 of the picture; fit 0.874x+11.7.
  - seed 43 (job 176): hard cut at frame 131 (5.46 s) to a close shot of the rabbit (frames 119 / 143); before it
    windows 1.37 / 0.65 (slight push-in), fit 0.860x+14.0, sharpness 0.79-0.98.
  - seed 44, base-format prompt (job 176): no cut, start framing held 10 s; windows 0.118 / 0.123; fit 0.855x+15.1;
    sharpness 0.86-0.95; 80 % still pixels.
  - Answer sent: the cut is Sulphur 3's reading of the free-prose prompt (seeds 43 and 44 cut, 42 pushes in), not our
    tree's (main cuts at frame 114 like ours on seed 44); the one-shot official format removes it on seed 44. Not
    rendered: seeds 42 and 43 in the official format, main on seeds 42 and 43 (nobody ordered them).
  - Job 175 shows `failed 7` in the broker list by plan (the converting job keeps one clip, then stops OutOfTime).
- Time guard of drive_t1140.py: a clip needs 1.07 x the longest kept render of the same label and cell (ex4so: +15 s);
  run1140.sh's reserve is 30 s. Job sizes: the converting job keeps one 49-forward clip, a cache-read job two.
- Root commits (fasth3-opt): 4631dcd32251, d6bb1f2f25af, 23c5585e70f3 (run 4168), 43cea912c5b3 (run 4176).

## The code change (waits for its device run)

Commit e73131f2687c957020102f8e93ead747e17b0cb2 on branch `ttp/t1140-sulphur-3-sulphurai-bring-up-on-h3-fetch-land`
(parent d9c1e2311e22 = origin/ltx-rt at 05:30 PST; 80 added lines): MiniMaxH3TurboPipeline merges its adapter onto a
single transformer file too; HyperFlow on a single file is refused before the weights load; the single-file weight
cache name gains `_merged`. Two new CPU tests pass on it and fail on the base's pipeline file. `ttp checks --target
origin/ltx-rt`: 4 passed (the rerun of the added tests was skipped: the checks script collects none of them).
Ponytail verdict: pass (state/runs/4159/ponytail.json). Committed with SKIP=check-models-do-not-import-tests: that hook
fails on the unchanged tip in an LTX file (LTX work is stopped).

After `JUDGE land` with code 0 and a clip that reads right:
1. `git -C tt-project/worktrees/t1140-land fetch origin ltx-rt`; if the tip moved, rebase the one commit, rerun the two
   tests by id, `ttp checks --target origin/ltx-rt --detach` and the ponytail lane on the new head, and say the device
   run was on the earlier head.
2. Size check `git diff --numstat origin/ltx-rt...HEAD`, then `ttp push --detach` from the `-land` branch.
3. `ttp note "landed: <sha> ..."` and `ttp note --to sulphur "... [Authored by AI]"`: a Turbo pipeline given a single
   file now merges the adapter where it ran silently without it; a pre-merged file plus an adapter path would merge
   twice; HyperFlow on a single file is refused; the single-file cache name gains `_merged`.

## Facts found so far

- Steps 1-2 (sent 02:45 PST): s3.safetensors 40.2 GB, sha256 410bfffc7dd9...0a64 equals Hugging Face's; ComfyUI
  'pruned' layout, 532 tensors, loads unchanged (H3_TRANSFORMER_FILE, layout comfy_pruned); no low-step versions.
  tt-metal main reads it as a regular folder: /home/smarton/models/sulphur-3/h3-layout (SOURCE.json: worst AdaLN
  error 2.14e-4).
- Adapter clips run on that folder with the adapter merged in the tree (LightX2V 312 targets, shift 6/3, 4 forwards;
  HyperFlow 316 targets, shift 12/3, 8 forwards: its 4 time-embedder targets land on base H3's time embedder, which
  Sulphur 3 keeps). The converting job's load record gives `merged_targets` (R/out/<label>/setup.jsonl).
- The ltx-rt tip pins umd d89e5207, which is not on GitHub's tt-umd; build1140.sh fetches it from sulphur's merge tree
  clone (read only). Told sulphur (note 4b9812b520305488).
- run1140.sh: a tree copy with BUILD.wt runs on the build worktree it names (build commit D/COMMIT.build, kernel cache
  R/jit-tip).
- Kept clips (jobs): s3-alley-10-f49-d-s6 (140), s3-ex4s-10-f49-d-s44 (142), s3-alley-10-f49-a-s6 (154),
  s3-ex4s-10-f49-a-s44 (156), s3h-ex4s-10-f49-e-s44 and s3h-alley-10-f49-e-s6 (163, tt-metal main ef845e9eb28a). All
  six are on the page with their rows and what I saw (seen1140.json).
- Tree defaults against speed defaults off at 49 forwards: for this file the tree picks no sparse attention, no
  low-resolution steps and no step cache (policy.py has no entry for its digest), so the legs differ only in the
  attention matmul precision and the precomputed AdaLN table. Hedgehog: 34-42 dB before the cut, both legs cut (frames
  104 and 114). Alley (text only): same scene, details differ from frame 0 (about 12 dB); main differs from both by as much
  (JUDGE A above).
- Looked at (stills, crops, difference frames; nobody watched motion): see D/seen1140.json and TABLE.txt.

## Tools

- Page and table: `cd /tmp && tt-project/harness/bin/fasth3-cpu python_env/bin/python -I D/page1140.py` (absolute
  paths; about 1 min a new clip, cached clips are instant (R/page/<name>.json: delete a clip's file to redo its
  crops); one fasth3-cpu process at a time; longer than a few minutes: `ttp detach <name> -- bash -c '...'`, it has
  no --step option). What I saw goes in D/seen1140.json.
- Two legs of one noise: `fasth3-cpu python -I D/legs1140.py A.mp4 B.mp4 sheet.jpg`.

## Left

JUDGE BC (adapter clips
and their rows with merged-target counts), JUDGE land and the landing, the CPU reference (Sulphur 3 + LightX2V,
448x256, 124 frames, authors' code: only with free cores of ours and 120 GB MemAvailable, after the references of
tasks #1124 and #1135; not started), the final o425 receipt, cleanup of regenerable data under R.

o425: milestone receipts filed: s3-first-clips 06:43 PST (run 4176), s3-cut-seeds 08:04 PST (run 4192). Progress
recorded 05:03, 05:42, 06:22, 06:43, 07:35, 08:04 PST; tell1140.sh records one with each new clip; next by 10:04 PST
(R/told/DEADLINE is 09:43 PST: the probe wakes a model then if nothing came; set it 2 h after the last progress when
it fires). Milestone beside-arms is task #1123's. The final receipt waits for the adapter rows on the checked page.

## For the final hand-off (not filed yet)

- Follow-ups: (1) HyperFlow merged in the tree onto a single transformer file (its 4 time-embedder targets need the
  time embedder and AdaLN linears from the base H3 folder; today the pipeline refuses it); (2) a device run of the
  single-file + adapter path (CPU-tested only; tonight's adapter clips run on the folder copy); (3) the reviewer's
  note: one merge hook instead of two; (4) the pre-commit hook `check-models-do-not-import-tests` fails on the ltx-rt
  tip in `models/tt_dit/tools/diffvae_bench.py:756` (an LTX file: held by the LTX stop); (5) the ltx-rt tip pins umd
  d89e5207, absent from GitHub's tt-umd (sulphur told, note 4b9812b520305488).
- `self_check`: the two new tests fail on the base's pipeline file (`AttributeError: ... no attribute
  'merged_targets'` and `... '_transformer'`) and pass on e73131f2687c (`2 passed`).
- The first tip build ended 128 at 05:16 PST: first error line "fatal: git upload-pack: not our ref
  d89e520766e98a10016df312200b6d4f3833ed60"; fixed by fetching that commit from sulphur's merge tree clone.
- Main-leg job 151 ended exit 7 with no clip ("OutOfTime: s3h-alley-10-f49-e-s6: 146 s left, the clip needs about
  235 s"): it was the job that converts the weights; job 163 renders from its cache. Its log:
  /var/log/tt-device-broker/2026-12-02_121440_151.log (first error line 193; sent to the user 06:22 PST).
- `seen1140.json`, `page1140.py` and `method1140.py` are tracked in the root since a20f721927cf: after an edit,
  `tt-project/harness/bin/tp-commit "tt-project: t1140 <what>" <paths>`.

## State of 08:06 PST (run 4192, standard wake)

- JUDGE cut done and told (above). Nothing else judged; no code change in this run.
- blx04's line at 08:03 PST: running 183 (task #1123); waiting 184, **185** (ours, s3hf.2, HyperFlow 8 forwards),
  187-191, **192** (ours, s3ln.1, the landing clip on e73131f2687c), **193** (ours, s3lx.2, LightX2V 4 forwards), 194.
  s3lx.1 was job 167 (ended 7 by plan). Chains alive: s3lx, s3hf, s3ln; detached: land1140 (run 4159), seq1140b,
  clean1140 (run 4168).
- Next wake: tell1140.sh; `JUDGE BC` once the adapter chains ended (read the clips, the merged-target counts and the
  rows; seen1140.json keys are the clip names and the rows `ex4-low`, `alley-low` or what page1140.py prints),
  `JUDGE land` once job 192's clip is there (then the landing steps above).
- The cleaner deleted the Sulphur 3 file's weight cache (39 G; /home 509 G free): a later job on the plain file converts again.

## State of 09:20 PST (run 4203, standard wake)

- JUDGE land done (marker R/told/JUDGED-land): the job 192 clip (Sulphur 3 folder copy + LightX2V, 4 forwards, landing
  head e73131f2687c, tree defaults) reads right by RULE.txt. Start scene held with a slow push-in to about frame 104,
  sign text sharp at frames 0, 8, 24; dissolve at frames 108-116 into a closer shot (the 50-step legs cut at 104-114 on
  this seed); windows 1.25/1.05 but the difference frames show letter edges and near-black leaves, no flickering
  texture; sharpness lowest 0.87; luma fit 0.895x+15.0 (f8) to 0.906x+13.7 (f120); same subjects, layout and colours as
  the four-off leg of the same noise (job 193: 46.2 dB f0, 31.8 f8, 27 f24-60, 18-20 after the scene change). Not in
  the rule: the clip brightens about +10 grey levels over the first 8 frames (four off: +9.2; base H3 + LightX2V on this
  picture: -0.3; Sulphur 3 at 50 steps: +1.2), so it is the adapter on Sulphur 3, not the four speed defaults. Nobody
  watched motion.
- Job 192 read the merged cache job 167 wrote on tree b6a097564b9a (`merged_targets` null in its own record): the
  merge itself did not run on the landing head on the device; it is host-side and CPU-tested.
- Merged targets from the converting jobs' logs: LightX2V "merged 312 targets, strength 1" (job 167,
  /var/log/tt-device-broker/2026-12-02_133655_167.log line 138); HyperFlow "merged 312 targets, strength 1" plus
  "both time embedders fused in float32" (job 185, /var/log/tt-device-broker/2026-12-02_151915_185.log lines 138, 181).
- LightX2V four-off clips (job 193) read and on the page (25 clips): s3lx-ex4s-10-f4-d-s44, s3lx-c4-10-f4-d-s42 (a
  clean single shot, sharp from frame 0, no cut), and the tree-defaults leg s3lx-ex4s-10-f4-a-s44 (job 192).
  seen1140.json keys added (root commits 216da3258755, c9cd24ce5054). Legs sheet: look/legs-s3lx-ex4s-10-f4-d-a.jpg.
- The ltx-rt tip had moved (d9c1e2311e22 -> 946933ca6e94: float32 VAE encoder default, two v1t commits; no file
  overlap). Rebased: landing head is now 2e90730cfb744e99b283617919106848532a7542 (same patch-id
  eda693381abe2f63e70e7783a5ee02cf5b7ca57a as e73131f2687c, which reviews #1153 and #1154 passed). On it:
  `ttp checks --target origin/ltx-rt` 4 passed (state/runs/4203/checks.log); the test file by id 17 passed, 1 skipped
  (state/runs/4203/out/clip-1.log). The device run was on e73131f2687c, before the rebase.
- Push: `ttp push --detach` started 09:19 PST, marker
  /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1140-20261202-171903-2451548.json. It landed in this run
  (next section); the `landed:` note and the note to sulphur were sent by hand (no landed1140.sh exists).
- Obligations: o425 progress filed 09:16 PST (cut answered: seed 44 cuts at frame 114, seed 43 at 131, seed 42 no cut,
  main cuts at 114, the official prompt format no cut); o426 receipt filed 09:16 PST (Sulphur 3 at 50 steps is a
  working full-steps finetune). Both texts first said 09:35 PST; corrected by a progress line on each. Three
  seen1140.json texts said "Read 09:30 PST"; fixed to 09:15 PST. My milestone note headed 09:22 PST was written at
  09:19 PST. Use `TZ=America/Los_Angeles date` for every time written.
- R/told/DEADLINE reset to about 11:16 PST (next o425 progress).
- Left: JUDGE BC's HyperFlow part (job 206: ex4s-10-f8-d-s44 and c4-10-f8-d-s42, place 6 in blx04's line at 09:19
  PST): read the clips, add the seen1140.json texts, rebuild the page, `touch R/told/JUDGED-BC`, file the final o425
  receipt. Then delete /home/smarton/fasth3/data/t1140/dit_cache-s3h (look first; note the G freed). The CPU
  reference: next section.

## State of 09:32 PST (run 4203, after the landing)

- LANDED: 2e90730cfb744e99b283617919106848532a7542 is on origin/ltx-rt since about 09:23 PST (checked by fetch; push
  log state/pushes/t1140-20261202-171903-2451548.log: leak scan clean, 182 passed/2 skipped, 126 passed, 620 passed/1
  skipped). `ttp note "landed: ..."` posted; note to sulphur filed as 56ba248711a263a2 (text:
  state/runs/4203/out/sulphur-note.final.txt). Markers R/told/LANDED-noted and R/told/SULPHUR-noted touched by hand.
  Sulphur's server (read only: ltx_server/config.py, hotswap.py) sets the adapter path only on the folder modes and
  the transformer file only on the 10Eros modes, so the landing changes no served mode.
- Not covered by a device run: the single-file + adapter path (CPU tests only); the merge itself on the landing head
  (job 192 read the merged cache job 167 wrote on tree b6a097564b9a); the rebase onto 946933ca6e94 (same patch-id).
- CPU REFERENCE started 09:28:53 PST: `ttp detach --step none --cores 4 --mem-gb 140 ref1140 -- bash
  tt-project/t1140/ref1140.sh` (pid 3165784; log and rc: state/runs/4203/ref1140.log, ref1140.rc; exit code also in
  tt-project/t1140/ref1140.done). It is task #1124's ref1124.py (authors' code: the official Diffusers MiniMax-H3
  modular pipeline, fp32) with `--model /home/smarton/models/sulphur-3/h3-layout`, LightX2V v1.3 weights, 448x256,
  124 frames, the hedgehog start frame, seed 44: the same arguments as #1124's base H3 reference
  /home/smarton/fasth3/data/t1124/ref-ex4-lx (105.8 minutes; forwards 19-23 minutes each), so the two start from the
  same noise and differ in the transformer only. Output /home/smarton/fasth3/data/t1140/ref-s3lx-ex4 (forwardNN.pt
  per forward, noise-*.pt, r3.mp4, record.json, DONE). Expected end about 11:15 PST. If it dies (exit 75: host
  memory), start it again the same way: forwards on disk are replayed. Root commit 23f61b0cac7c holds ref1140.sh and
  tell1140.sh's new line.
- 09:31 PST: the official pipeline loaded the Sulphur 3 folder (ref1140.log: "components loaded in 30s; transformer
  dtype torch.float32") and put LightX2V on it ("LightX2V adapter: 312 modules, rank 128, alpha 8.0, video shift 6.0,
  audio shift 3.0"); the forwards run.
- tell1140.sh prints `JUDGE ref` once ref1140.done exists (marker R/told/JUDGED-ref). What JUDGE ref does:
  1. Read record.json (noise_sha256 must equal #1124's 8372250e..., 9449f1c3..., dfddd5cf...) and r3.mp4.
  2. Against #1124's base reference r3.mp4 (same noise): frame luma over frames 0-8. Our device clips of Sulphur 3 +
     LightX2V brighten by about +10 grey levels over the first 8 frames with the four off and with tree defaults,
     base H3 + LightX2V does not (-0.3). If the authors' code brightens too, it is the adapter on Sulphur 3 and not
     our pipeline: say so on the page and in TABLE.txt.
  3. Device twin at 448x256, 124 frames, seed 44, from the reference's noise files: see how tt-project/t1124/
     run1124.sh feeds noise-*.pt to the device (plan ex4-s44, label lx.d; read only) and add that to run1140.sh. Run
     it on tree-e73131f2687c (it holds the landed patch) once as the folder (h3-layout + LightX2V) and, if a model
     load allows, once as H3_TRANSFORMER_FILE=s3.safetensors + MINIMAX_H3_LORA_PATH: that is the device run of the
     single-file + adapter path that is still owed. Through blx04's broker, 600 s, at most 3 of my jobs waiting.
  4. PSNR per frame twin against reference, row and cell on the page, `touch R/told/JUDGED-ref`.
- Still left besides: JUDGE BC's HyperFlow part (job 206, place 6 in blx04's line at 09:26 PST), the final o425
  receipt, then deleting dit_cache-s3h. o425 progress is due again by about 11:16 PST (R/told/DEADLINE).

## State of 10:30 PST (run 4223, after the host reboot of 09:55 PST)
- blx04 rebooted (up again 09:55 PST). Lost: the detached jobs of run 4203 (s3hf chain, ref1140, clean1140) and
  broker job 206 (expired in the queue). Relaunched under run 4223 the same way (logs and rc in state/runs/4223/):
  the s3hf chain, `ref1140` (forward 1 replayed from disk, forward 2 ended 10:18 PST, about 17-19 minutes a forward:
  forward 4 ends about 10:56 PST, then the decode) and `clean1140`.
- HYPERFLOW CLIPS RENDERED: blx04 job 226 (10:00-10:10 PST, exit 0, tree b6a097564b9a, four off) kept both:
  /home/smarton/fasth3/data/t1140/out/s3hf.d/s3hf-ex4s-10-f8-d-s44.{json,yuv,aud.npy} and
  s3hf-c4-10-f8-d-s42.{json,yuv,aud.npy} (1344x768, 243 frames, 8 forwards, video shift 12). Stills at frames 0, 8,
  120, 242 read by me (tmp/look-s3hf-*.jpg): both coherent and sharp; in the start-frame clip the green "Greenfield
  Home & Garden" banner cross-fades into a flower photo with other lettering by frame 120 (characters and shelf
  stay); frame 8 looks a little lighter than frame 0 (as in the LightX2V clips: measure it). Nobody watched motion.
- THEIR EXPORT WAITS: the chain's post step (post1140.py --export through fasth3-cpu) waits on the task's one CPU
  place, which the reference holds until it ends (about 11:00 PST). Then it exports the two mp4s to
  /home/smarton/fasth3/private/sulphur3/clips/, sends one notify a clip, and the chain writes t1140/s3hf.done;
  clean1140 then frees the HyperFlow leaf in dit_cache-s3h. After that: `rm -rf
  /home/smarton/fasth3/data/t1140/dit_cache-s3h` if nothing reads it (no s3h/s3lx/s3hf chain alive) and `ttp note`
  the G freed.
- DEVICE TWINS OF THE REFERENCE (JUDGE ref item 3) are built and started 10:21 PST. Files (root commit 1f55facb039d):
  tt-project/t1140/run1140t.sh (job script; labels `s3f-lx.d` = H3_TRANSFORMER_FILE=s3.safetensors + LightX2V, the
  device run of the landed single-file path; `s3h-lx.d` = the folder h3-layout + LightX2V, the weights the reference
  loaded) and drive_t1140t.py (from tt-project/t1124/drive_t1124.py: 448x256, 124 frames, plan ex4-s44, start noise
  replaced by ref-s3lx-ex4/noise-*.pt, the record says so). Both run on tree-e73131f2687c (kernel cache jit-tip),
  four off, TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1140/dit_cache. Job 1 of each converts and writes the merged
  leaf and is cut by plan (exit 7), job 2 reads it and renders (job 3 if the 40 G read was slow after the reboot).
  Chains (max 3 jobs each): `T1140_RUN=run1140t.sh T1140_SHA=e73131f2687c957020102f8e93ead747e17b0cb2
  T1140_TREE="the landing head" T1140_NOPOST=1 T1140_OUT=/home/smarton/fasth3/data/t1140/twin/<label> ttp detach
  --idle-ok "waits on the blx04 broker" <s3tf|s3th> -- bash tt-project/t1140/chain1140.sh <s3tf|s3th> <label>
  ex4-s44 - 3`. At 10:21 PST both waited for a place: 8 FastH3 jobs were in blx04's line (the cap).
  Output per twin in /home/smarton/fasth3/data/t1140/twin/<label>/: `<label>-ex4-s44.json` (the record, written
  last), `.yuv` (448x256 yuv420p, 124 frames), `.aud.npy`, `.fwd.pt` (latents after each forward: compare with the
  reference's forwardNN.pt), `.rows.pt`, `done`, run.log. Nothing is exported or sent for them.
- tell1140.sh now prints `JUDGE ref` only when ref1140.done exists and both t1140/s3tf.done and s3th.done exist, or
  the time in R/told/REF-BY (13:20 PST) has passed; a twin chain that ended non-zero prints `JUDGE chain`.
- JUDGE ref, in order (items 1, 2 and 4 of the section above stay): the twins' records say `noise` replaced by the
  reference's; PSNR per frame of each twin's yuv against ref-s3lx-ex4/r3.mp4 and twin against twin (tools, read
  only: tt-project/t1124/method1124.py, look1124.py, crops1124.py, sheet1124.py; run through fasth3-cpu), beside
  task #1124's numbers for base H3 + LightX2V (its device twin against its reference); the latents after each
  forward against forwardNN.pt (PCC per forward). Twin against twin near bit-equal = the landed single-file path
  gives the folder's result on the device. Then delete the two twin leaves
  (dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln_*_merged and
  dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_*; about 63 G each) and note the G freed.
- Sent in this run: o425 progress at 10:22 PST (next by 12:07 PST, R/told/DEADLINE); note 18d32b5183811d58 to
  sulphur naming e50d1a29a6a1 (task #1155's one-hook fix, on ltx-rt since 09:41 PST) under the landing note.
- Next wake: `bash tt-project/t1140/tell1140.sh`; JUDGE BC for the HyperFlow clips (read them, seen1140.json
  texts through tp-commit, page1140.py through fasth3-cpu, TABLE.txt, `touch R/told/JUDGED-BC`), then JUDGE ref when
  it prints, the final o425 receipt, dit_cache-s3h deleted, the follow-ups of "For the final hand-off".

## State of 11:16 PST 12-02 (run 4233)

- JUDGE BC done: both Sulphur 3 + HyperFlow clips (blx04 job 226) read at 11:08 PST from strips, crops and
  difference frames (nobody watched motion); texts in D/seen1140.json, rows in TABLE.txt, `R/told/JUDGED-BC` set.
  Root commits 21ff3168fb70, 7b0ac89b25ab, 3009b7b02eb3 (the last one sets the read times to the clock's: I had
  written 11:25 and 11:35 PST unchecked; a correcting note went out at 11:15 PST).
  `s3hf-ex4s-10-f8-d-s44`: no cut, scene held 10 s, still windows 0.18/0.18, sharpness lowest 0.79 of the start
  picture at frame 23 (base H3 + HyperFlow 0.92), mean luma +0.5 by frame 8 and -1.0 by frame 120, the green
  banner cross-fades into a flower photo between frames 60 and 121. `s3hf-c4-10-f8-d-s42`: one clean shot.
- Adapter target counts (D/merged1140.json, copied from the converting jobs' logs; page1140.py prints them):
  LightX2V 312 of 312 (job 167); HyperFlow 312 merged into the transformer weights (job 185) + its 4
  time-embedder targets, which the tree adds onto base H3's time embedder with a hard check = 316 of 316.
  The earlier tell for the HyperFlow clips said "not recorded": the page and the hand-off carry the right count.
- JUDGE ref items 1 and 2 done ahead of the twins: D/refjudge1140.py (CPU only) writes
  /home/smarton/fasth3/private/sulphur3/ref/{REF.txt,numbers.json,look.jpg,clips/}; page1140.py adds the section
  "The reference by the authors' code" and the `ref` text of seen1140.json. Read 11:11 PST: the reference's noise
  equals task #1124's; Sulphur 3 + LightX2V by the authors' code at 448x256 holds the start scene for all 124
  frames and does not brighten (mean luma +1.2 by frame 8, -0.8 by frame 120). Yardstick from task #1124 (base H3
  twin against its reference): PSNR mean 21.07 dB, frames 0-8 25.08 dB; state PCC 0.99998 / 0.99984 / 0.99765
  after forwards 1/2/3.
- o425: final receipt filed 11:13 PST (main leg and adapter rows on the checked page; it names the twins as still
  open). R/told/REF-BY and R/told/DEADLINE are both 15:31 PST now (1796254271): the reference alone is already read,
  so a wake before the twins exist would judge nothing. dit_cache-s3h deleted (under 1 G), noted.
- Twins: job 238 (s3tf.1) at place 2 and job 241 (s3th.1) at place 4 of blx04's line at 11:14 PST.
- Next wake (when `bash tt-project/t1140/tell1140.sh --probe` passes):
  `cd /tmp && /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
  /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1140/refjudge1140.py`;
  check each twin's record (noise replaced by the reference's, no warnings); read REF.txt (each twin against
  s3-ref, twin against twin, latents per forward, luma change by frame 8) beside the yardstick, and look.jpg;
  rewrite the `ref` text in seen1140.json; rerun page1140.py; tp-commit; delete the two twin leaves (look first)
  and note the G freed; `touch R/told/JUDGED-ref`; final hand-off with the follow-ups of "For the final hand-off".
  A twin that did not render by 15:31 PST: say so, quote its job log's last 20 lines and first error line.

## State of 11:36 PST 12-02 (run 4238)

- Twin 1 judged at 11:29 PST: blx04 job 238 (chain s3tf, the landed single-file path + LightX2V, tree e73131f2687c,
  448x256, 124 frames, noise equal by sha256, warnings []; the job merged 312 targets itself and wrote the cache).
  Against the authors'-code reference: PSNR mean 29.0 dB, frames 0-8 33.6, lowest 23.29; state PCC after forwards
  1/2/3 0.99999 / 0.99996 / 0.99969; luma +1.0 by frame 8 and -0.9 by frame 120 (reference +1.2, -0.8); look.jpg
  shows the same clip pose for pose. This is also the device run of the single-file + adapter path that follow-up
  (2) of "For the final hand-off" asked for: drop (2). Follow-up (3) is done by task #1155 (e50d1a29a6a1): drop (3).
- Written: the `ref` text of D/seen1140.json (root commit aa6c4a055626), page and TABLE.txt rebuilt (27 clips),
  `ttp note` and o425 progress sent about 11:31 PST, machine change ledger entries #6972, #6973, #6974 for this
  task's folders on blx04. The note to sulphur naming e50d1a29a6a1 went out in run 4223 (18d32b5183811d58).
- Twin 2 (blx04 job 241, chain s3th, Sulphur 3 as the folder copy + LightX2V) was still queued at 11:33 PST.
  `R/told/JUDGED-ref` is NOT set: the probe fires `JUDGE ref` once D/s3th.done exists or at 15:31 PST.
- Final wake (keep it cheap, about $5 is left of the task's $130):
  1. `bash tt-project/t1140/tell1140.sh`; rerun refjudge1140.py (command in the 11:16 section).
  2. Twin 2's record R/twin/s3h-lx.d/s3h-lx.d-ex4-s44.json: noise "equal", warnings [].
  3. `grep -n 's3h-twin' /home/smarton/fasth3/private/sulphur3/ref/REF.txt` (against s3-ref and against s3f-twin) and
     look at look.jpg.
  4. In D/seen1140.json replace the last sentence of `ref` ("The second twin ... was still in blx04's line when this
     was written.") with twin 2's result; rerun page1140.py; tp-commit both.
  5. Look, then delete with literal paths what no job reads: R/dit_cache (39 G) and R/jit-main (3.3 G); keep
     R/jit-tip (task #1143 reflinks it). `ttp note` the G freed; close ledger entries that named them.
  6. `touch /home/smarton/fasth3/data/t1140/told/JUDGED-ref`.
  7. result.json `done`: `message` = FINAL-DRAFT.md (this worktree) with `{{TWIN2}}` filled in; follow-ups (1), (4)
     and (5) of "For the final hand-off"; `self_check` from there; no new code, so no checks rerun.
  If job 241 did not render by 15:31 PST: say so in the `{{TWIN2}}` line, quote its log's last 20 lines and first
  error line, and still hand off `done` (the landed path's twin is judged).

## State of 15:27 PST 12-02 (run 4284): finished

- Twin 2 judged at 15:20 PST: blx04 job 266 (chain s3th.2; Sulphur 3 as the folder copy + LightX2V, tree
  e73131f2687c, 448x256, 124 frames, noise equal by sha256, warnings []). Against the authors'-code reference: PSNR
  mean 28.82 dB, frames 0-8 32.65, lowest 24.75; state PCC after forwards 1/2/3 0.99998 / 0.99995 / 0.99974; luma
  +1.0 by frame 8, -0.7 by frame 120. Twin against twin: 28.09 dB mean, 33.57 on frames 0-8. look.jpg: the same clip
  pose for pose in all three Sulphur 3 rows. Nobody watched motion.
- Job 241 (s3th.1) ended exit 7 at 12:02 PST with no clip: "T1140T loaded in 499.121 s (18 s left)" then "OutOfTime:
  s3h-lx.d-ex4-s44: 18 s left, the clip needs about 40 s" (/var/log/tt-device-broker/2026-12-02_185119_241.log line
  221 and its tail). The chain's second job waited out the broker hold (12:15 to 14:31 PST) and ran as job 266.
- `ref` text of D/seen1140.json finished (root commit 1968f803f7cf); page and TABLE.txt rebuilt (27 clips).
- Deleted R/dit_cache (101 G) and R/jit-main (3.3 G): 103 G freed by df; R holds 12 G. R/jit-tip kept (task #1143
  reflinks it). `R/told/JUDGED-ref` set; the probe prints "to tell: none" and no JUDGE line.
- Hand-off `done` filed from FINAL-DRAFT.md with the twin 2 line. Nothing is left running; no job of this task is in
  blx04's line.
