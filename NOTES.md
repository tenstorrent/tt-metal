# Task #1143 notes (full steps as the quality baseline)

## Sizing, written before the first submit (03:35 PST 12-02)
- One 10 s clip at 50 steps is 49 forwards. As served (front door, lane logs of the chat agent): ErosMax full and
  Mystic full 88-94 s a clip (about 1.8 s a forward with the file's speed defaults), base H3 full 112-116 s (about
  2.3 s a forward at HiFi2 / accurate).
- With the speed defaults disabled: 49 forwards x about 2.3 s = about 113 s, plus decode and text encode: about
  120 s a clip warm. First clip of a shape: about 40-50 s more for the kernels. Model load 65-123 s.
- One clip in a job: about 290 s. Two clips in one load: about 415-490 s. Both fit one 600 s job (run1143.sh ends
  itself at 570 s; the driver starts a clip only when it fits before second 530). A job that runs out keeps what it
  rendered and one more job renders the rest. No 10 s arm needs to drop to 6 s.

## What the arms are (labels of run1143.sh, arms of drive_t1143.py)
- B / D = label `v1nm025.d` / `v1n.d`, arm d: load MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=HiFi2,
  MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi2, MINIMAX_H3_SDPA_MM_FIDELITY=HiFi2, MINIMAX_H3_STEP_CACHE=0,
  MINIMAX_H3_ADALN_PRECOMPUTE=0; request H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0.
- A / C = label `v1nm025` / `v1n`, arm a: nothing sent (tree defaults: for these Comfy-pruned files on Blackhole
  to_qkv LoFi, FF-up LoFi, ring attention matmul LoFi, matmul mode balanced; no Sol-Attn, no low-res steps, no step
  cache at 10 s).
- E = label `h3.d`, arm d. Bisect labels `<model>.dg|dq|df|dx` = d with one default put back.
- 6 s step-cache pair: arm a against arm n (MINIMAX_H3_STEP_CACHE=0) in one load.

## Files
- Job set: tt-project/t1143/ (run1143.sh, drive_t1143.py, chain1143.sh, post1143.py, early1143.sh, prep1143.sh).
- Data: /home/smarton/fasth3/data/t1143 (tree of b6a097564b9a, linked caches, out/<label>/).
- Results: /home/smarton/fasth3/private/full-steps (RULE.txt written 03:05 PST before any clip was opened; clips/,
  diff/, pages/index.html, measures.json, windows.json).

## Chains (ttp detach names; marker tt-project/t1143/<name>.done)
- t1143-b: chain `b`, label v1nm025.d, plan alley-10-f49-d-s6, optional ex4s-10-f49-d-s44. blx04 job 143, submitted 03:29 PST.
- t1143-early-b: early1143.sh, exports and notifies B's alley clip beside the as-served Mystic full clip.
- t1143-a: chain `a`, label v1nm025, plan alley-10-f49-a-s6, optional ex4s-10-f49-a-s44.
Alley windows (fixed positions, the camera pushes in so nothing is static): plants (384,400,192), wall (848,96,192).
- t1143-c: chain `c`, label v1n, plan alley-10-f49-a-s6, optional ex4s-10-f49-a-s44.
- t1143-a: blx04 job 144, submitted 03:32 PST.
- `t1143-e` (gate1143.sh e h3.d ...): arm E, base H3 full with step cache off; `t1143-d` (gate1143.sh d v1n.d ...): arm D.
  Both wait behind the gate (at most 3 jobs of ours on blx04); e passes first. Launched 03:57 PST.
- Job 147 = chain c (arm C, v1n tree defaults), submitted 03:48 PST.

## State at 04:30 PST 12-02 (run 4155)
- Urgent update of 03:57 PST: job 147 (chain c) cancelled by `tt-device-mcp kill 147` (c.state moved to
  c.state.j147-cancelled). The freed place went to gate e: blx04 job 152 = arm E (h3.d), submitted 04:15 PST, behind
  task 1124's job 148. Chain c was relaunched in run 4155 as `t1143-c` (gate1143.sh c v1n ...): it and `t1143-d`
  (run 4138) wait behind the gate.
- Speed defaults on at 10 s, by code (to confirm from the first job record's `applied`): a comfy_pruned file builds with
  adaln_curve on (pipeline_minimax_h3.py:2019), so every job runs AGMM balanced (transformer_block_minimax_h3.py:98,
  agmm_config.py:100), to_qkv LoFi and FF-up LoFi (block :101-102, :157, :182) and ring attention matmuls LoFi
  (block :161; attention_minimax_h3.py:319-329 sets it back to LoFi). policy.py:124/128 cover only non-pruned presets.
  So A differs from B and C from D at 10 s: both arms per build stay. The `.d` labels run AGMM accurate and HiFi2.
- Control: task 1140's Sulphur 3 at 50 steps (comfy_pruned load, defaults disabled, HiFi4) on alley seed 6 is clean:
  /home/smarton/fasth3/private/sulphur3/clips/s3-alley-10-f49-d-s6.mp4. It is in our index by reference
  (`post1143.py --s3`; crop box in crops.json). Its hedgehog seed 44 clip did not exist at 04:20 PST: run
  `post1143.py --s3` and `--method` again when it does (milestone one-finetune-full, due 08:00 PST).
- 6 s step-cache pairs: not queued yet (the three places are taken by 143, 144, 152, then d and c). Plans checked with
  `run1143.sh <sha> v1n check`: label v1n plan `alley-6-f49-a-s6,alley-6-f49-n-s6` optional
  `ex4s-6-f49-a-s44,ex4s-6-f49-n-s44`; label v1nm025 plan `alley-6-f49-a-s6,alley-6-f49-n-s6`; label h3.d plan
  `alley-6-f49-d-s6` optional `ex4s-6-f49-d-s44`. Launch each through gate1143.sh under a new chain name (s6c, s6a,
  s6e) only after the 10 s chain of the same label is done (c.done, a.done, e.done), and after any bisect gates.
- Obligation o426: milestone mystic-full-pair (05:00 PST) needs B's clip path + its switches line posted, then
  `ttp obligation receipt o426 "<evidence>" --milestone mystic-full-pair`.

## State at 04:40 PST 12-02 (run 4155, second part)
- Jobs 143 (arm B) and 144 (arm A) FAILED at 04:27 / 04:29 PST, exit 6, about 90 s each, after the model load, on a
  line of my driver: `AttributeError: module ...policy has no attribute 'SOL_DEFAULT_ON_TEXT'` (drive_t1143.py:240, the
  record's policy dump). No clip kept. Fixed (the dump now walks `SOL_DEFAULT_ON_*` by getattr); every pipeline, policy
  and hook name the driver uses was then checked against the tree on CPU. Commit 80546cd4d351 on fasth3-opt.
- FastH3 may have at most 8 jobs waiting on blx04: a new submit is refused and retried each minute (chain d).
  So job 152 (queued 04:15 PST as arm E, label h3.d, chain e) was given to arm B: `tt-project/t1143/label.h3.d`
  (one-shot, read by run1143.sh at job start, then renamed `label.h3.d.used-<job>`) = label v1nm025.d, plan
  alley-10-f49-d-s6, optional ex4s-10-f49-d-s44. Its clips land in out/v1nm025.d/; early-b (run 4138, still
  running) exports and notifies the alley clip. Chain e's own post step runs on h3.d and exports nothing: run
  `post1143.py v1nm025.d` by hand for the hedgehog clip.
- Waiting to submit: chain d (arm D, v1n.d; retries under the cap), then gates `t1143-a2` (arm A, chain name a2) and
  `t1143-c` (arm C), both run 4155. Arm E: if job 152 ends 0, chain e is done without E: relaunch as
  `ttp detach --idle-ok "waits on the blx04 broker" t1143-e2 -- bash tt-project/t1143/gate1143.sh e2 h3.d
  alley-10-f49-d-s6 ex4s-10-f49-d-s44`. If it ends 7, chain e submits one more job itself, and that one is E.
- v1n is TenStrip's 10Eros_Max_h3_hybrid_beta5 (non-turbo beta 5, not v1.0); v1nm025 is our own 0.25 Mystic fuse.
- ltx-rt tip is d9c1e2311e22 (a main merge landed); the four pruned-file defaults are unchanged there
  (transformer_block_minimax_h3.py:102-106, :165). My jobs render tree b6a097564b9a.
- Fix shape if B and D are clean and A and C are not (not written yet, needs the evidence first): the block's own
  comment says only the 10Eros low-step output was checked at LoFi. Add a policy set of the three full-steps digests
  (EROS_MAX_V1_NON_TURBO, EROS_MAX_V1_MYSTIC_FULL, EROS_MAX_V1_MYSTIC_FULL_025), have `_build_transformer`
  (pipeline_minimax_h3.py:2028 on the tip; the digest is `self._lowres_weights()`) pass a flag so the block resolves
  AGMM accurate and HiFi2 for them (block :102 `pruned=`, :105 `lofi_default`, :165 `sdpa_matmul_fidelity`). Unit
  test: the config a pruned full-steps digest builds with. Land from a `-land` branch off origin/ltx-rt.

## Next step on wake
1. Read tt-project/t1143/e.results (job 152 is arm B now), early.b.notify.txt and out/v1nm025.d/v1nm025-alley-10-f49-d-s6.json (noise sha,
   `applied`, load switches, step_cache_log).
2. Look at the clip (frames 24, 120, 216), its difference video, pick the seated-woman crop box, add to crops.json,
   run post1143.py --crops; notify readings beside served-mysticfull-alley-s6 and the Sulphur 3 clip; file the receipt.
3. When A (out/v1nm025/) is exported: A against B by looking first, numbers after; then C, D, E; hedgehog: --method.
4. A wrong and B right: bisect gates (.dg/.dq/.df/.dx, one job each). B as wrong as A while Sulphur 3 is clean on the
   same path: the model or the recipe, not a default and not the load: say so.
5. Then the 6 s pairs (above), TABLE.txt, the page, the conclusion.

## State at 04:48 PST 12-02 (run 4155, third part)
- Milestone one-finetune-full done: task 1140's Sulphur 3 clips at 50 steps, both scenes, are in our index, table and
  page (`post1143.py --s3`, `--method`); readings in seen.json; crops under full-steps/crops/hedgehog-s3-*.jpg. Alley
  clean; hedgehog sharp (sharpness share f8/f24/f120 1.11/1.10/1.45), still to a scene cut at frame 114 (windows are no
  stillness measure after it). Notify queued, receipt filed (`--milestone one-finetune-full`).
- Sulphur 3 ran with all four pruned-file defaults disabled at HiFi4 plus the VAE decoder at HiFi4: the full list is
  variant d of tt-project/t1140/run1140.sh (lines 68-70); its record's load_env lists only 3 of the 7 (T1140_LOAD_KEYS).
  The table now reads the list from that script (post1143.py `switches()`, commit c2e903aabcc5 on fasth3-opt). Its
  record: ring attention built at HiFi4, 3.5 s a step. Task 1140 has no tree-defaults Sulphur 3 arm.
- blx04 disk gate: since about 04:40 PST every FastH3 submit is refused (`fasth3-blx04-disk`: data folder 1166 G,
  limit 1150). Queued jobs are not affected (job 152 = arm B stays). Chain d retries its submit 40 times (to about
  05:40 PST), then ends refused; gates a2 and c follow with their own 40 tries. High notify sent to the coordinator at
  04:47 PST. Our folder is 7 G (6 G the jit copy, needed). t1060/dit_cache is read by tasks 1124, 1122: not ours to
  delete. On wake: `tt-project/harness/bin/fasth3-blx04-disk; echo $?`; if a chain ended refused (d.state last line
  `refused` and its detach .rc present), relaunch it through gate1143.sh under a new name (d2, a3, c2) once the gate
  passes.

## State at 05:08 PST 12-02 (run 4155, fourth part): the 04:50 PST update
- Update of 04:50 PST (coordinator), acked: (1) the first pair is arm B (blx04 job 152) beside the chat agent's
  front-door Mystic full alley clip as arm A; (2) once B is read, split which of the four defaults does it, and if B is
  clean the fix is "ComfyUI-layout files leave those defaults" as its own commit; (3) one line on the low-step files.
  New milestone `mystic-full-pair-0600` (due 06:00 PST): paths of the first pair posted, then
  `ttp obligation receipt o426 "<evidence>" --milestone mystic-full-pair-0600` (and `--milestone mystic-full-pair`).
- Point 1 checked: /home/smarton/chat-run/hf/alley/mysticfull-alley-s6.mp4 (mode h3-10eros-max-mystic-nt, seed 6,
  rendered 02:26 PST 12-02 on om-f3-gbh01, video_30082, 88.2 s, serving's own release) is 1344x768, 243 frames, same
  prompt file as our alley case. The pipeline's start noise depends only on seed and shape
  (pipeline_minimax_h3.py:2614), so it is arm A when serving passes the seed on unchanged (task 1123's check). B's
  noise sha must equal task 1140's seed 6 alley one: video 4e80fa05c9671667 (check it in B's record).
- Point 3 answered (ttp note 05:02 PST): v1t and v1tm025 carry `adaln_t_table` like v1n and v1nm025, so the same four
  defaults are on for them at 8 forwards, and H3_SOL_ATTN=0 changes none (pipeline :3931, block :161, attention :325).
- A notify is relayed only when its run ends (daemon.py `_finish_worker` -> `relay_worker_notifies`). The detached
  t1143-early-b belongs to run 4138, which has ended: its `ttp notify` is probably never relayed. It still writes
  tt-project/t1143/early.b.notify.txt (the pair text). The pair notify must be sent by the wake run, which then hands
  off at once.
- post1143.py (commit bc9174df5ae9 on fasth3-opt): `--text <ours> <front-door row>` prints the pair text (both paths,
  difference videos, crops, `POST1143_SEEN` as the "What I see" line, same-start check from seed/size/frames, our
  clip's switches from its record, the front-door clip's render date, box, job, and its defaults by code). Under
  2000 characters with a 170-character seen line on the Sulphur 3 stand-in: check `wc -c` with B's row.
  `frames_of` now decodes with `-vsync 0`: served streams start at pts 0.083 and gave 245 frames (2 copies of frame
  0); now 243, so `--pair` is frame-aligned. Served rows re-measured (changes under 0.05 grey levels; the old file is
  measures.245-frames.json). A label run now also makes the crops of crops.json; B has a guess box `servedbox`
  [760,380,224,256] (the front-door clip's box): replace it with a `woman` box after looking.
- blx04 disk gate passes again (05:00 PST). Arm D = job 159 (chain d, 04:58 PST). Chain c (arm C) holds the gate and
  retries under the FastH3 cap of 8; a2 (arm A) waits behind it: the order D, C, A the update asks for.

## Next step on wake (replaces the list above)
1. `cat tt-project/t1143/e.state`; read out/v1nm025.d/v1nm025-alley-10-f49-d-s6.json (noise sha, `applied`, load
   switches) and tt-project/t1143/early.b.notify.txt. If the record exists but the text does not, run
   `post1143.py v1nm025.d` by hand.
2. Look at B's frames 24/120/216, its difference video, the crops beside served-mysticfull-alley-s6 and the Sulphur 3
   clip. Fix the crop box (label `woman`), `post1143.py --crops`.
3. `POST1143_SEEN="<one line>" post1143.py --text v1nm025-alley-10-f49-d-s6 served-mysticfull-alley-s6`, check the
   length, `ttp notify` it; receipts for both milestones; seen.json, `--table`; `ttp obligation progress o426`.
4. B clean: launch the four split gates (.dg/.dq/.df/.dx labels, plan alley-10-f49-<arm>-s6, one job each, under the
   3-job limit: they go before A and C if places are short) and start the fix on a `-land` branch. B as wrong as A:
   say so plainly; D (job 159) decides whether the raw file is wrong too.
5. Hand off at once after the notify so it is relayed; later wakes: hedgehog (`--method`), D, C, A, E, 6 s pairs.

## State 05:40 PST 12-02 (run 4163)
- Arm B (v1nm025.d, blx04 job 152, ended 0): both clips exported. Alley 145.9 s, hedgehog 127.3 s device time.
  Noise alley 4e80fa05c9671667 (= task 1140's seed 6), hedgehog 3cf73970d8b8d41b.
- Read (seen.json, crops.json `woman` and `reel` boxes, TABLE.txt, page rebuilt 05:31 PST):
  alley: face with eyes, nose, mouth, steady over frames 184-240, sharp leaves and planks; the front-door clip smears
  them. Hedgehog: sharpness share f0 0.84, f24 0.74, f120 0.80 against front door 0.65 / 0.70, base H3 full as served
  1.23 / 1.71, Sulphur 3 1.10 / 1.45. So the four defaults explain part; Mystic full stays soft with them disabled:
  a second cause (v1n itself, the 0.25 fuse, or the 50-step sampling). D (job 159) and C (job 161) separate them.
- Pair notify queued 05:29 PST (relayed when run 4163 ends); receipts filed for mystic-full-pair and
  mystic-full-pair-0600; progress filed. Chat message: state/runs/4163/message.txt (in result.json `message`).
- Gates launched 05:27 PST from run 4163 (detach names t1143-dg, -dx, -e2, -dq, -df; state files dg/dx/e2/dq/df.state):
  v1nm025.dg/.dx/.dq/.df plan alley-10-f49-<arm>-s6, one job each; e2 = h3.d alley + hedgehog (arm E). They pass the
  gate as places free. In line now: 159 (D), 161 (C), 164 (A own noise, chain a2).
- Disk update done: deleted jit/tt-metal-cache721253017192913126 (2.2 G reflink copy, no job of mine wrote or needs
  it: job 152 used tt-metal-cache13535927564808533182). Data folder 4.3 G.
- post1143.py `--text` prints an empty release for our clips ("release ."): fill it by hand (tree b6a097564b9a) or fix.

## Next step on wake (replaces the list above)
1. Write the fix now, it needs no job result: `-land` branch off origin/ltx-rt (git worktree of my own). ComfyUI-layout
   full-steps files (v1n, v1nm025; digests EROS_MAX_V1_NON_TURBO, EROS_MAX_V1_MYSTIC_FULL, EROS_MAX_V1_MYSTIC_FULL_025)
   leave the four defaults: `_build_transformer` (pipeline_minimax_h3.py:2028 on tip d9c1e2311e22) passes a flag, the
   block resolves AGMM accurate and HiFi2 (transformer_block_minimax_h3.py :102 `pruned=`, :105 `lofi_default`, :165
   `sdpa_matmul_fidelity`). Env switches still win. CPU unit test on the config such a digest builds with: fails
   before, passes after (exact test ids; run on the base commit too). `ttp checks --target origin/ltx-rt`.
   Opus ponytail-lane subagent on the diff. Do NOT push before own arm A (job 164) shows the miss on our noise.
2. As jobs end: `post1143.py <label>` (v1n.d, v1n, v1nm025, v1nm025.dg..., h3.d), `--method`, look at frames and crops,
   seen.json, `--pair`, `--table`. `ttp notify` each pair the minute it exists; `ttp obligation progress o426`.
3. A misses and B passes on the same noise: one device run of the default path on the landing head (600 s), then
   `ttp push --detach`, `landed:` note, `ttp note --to sulphur "... [Authored by AI]"` with the env switches that give
   the clean arm today and the device seconds (alley 88.2 s as served, 145.9 s with defaults disabled).
4. The second cause: D against B says whether the fuse adds softness; D against E (h3.d) whether v1n itself is soft.
   If v1n is soft with defaults disabled, the next check is its card's ComfyUI workflow (sampler, shift, CFG) against
   what run1143 used (shift 12.0/3.0). CPU reference at 448x256 is about 16 h: not started; name the smallest scene.
5. Still open: 6 s step-cache pairs (after the 10 s chains), whether tt-metal main loads v1n, conclusion, final receipt.

## State 06:40 PST 12-02 (run 4166) — replaces "Next step on wake" above
- Fix commit dc9000fec71066435b7aa5c35471b73a4ec5323e on branch `ttp/t1143-full-steps-as-the-quality-baseline-mysti-land`
  (worktree tt-project/worktrees/t1143, base origin/ltx-rt d9c1e2311e22), NOT pushed. 102 added lines.
  `policy.PRUNED_SPEED_DEFAULTS_OFF` (digests of v1n, v1nm, v1nm025) -> `speed_defaults=False` pipeline -> transformer ->
  block: AGMM accurate, to_qkv / FF-up / ring attention matmuls HiFi2 unless an env switch asks. Low-step files, adapter
  pipelines and full checkpoints unchanged. Test `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py`: head 23
  passed (state/runs/4166/out/clip-7.log, clip-9.log), parent with the head's test file 8 failed 15 passed
  (out/clip-8.log). `ttp checks --target origin/ltx-rt` rc 0 (state/runs/4166/checks1143b.rc). Review pass after one
  fix round. Committed with SKIP=check-models-do-not-import-tests (hook fails on untouched LTX file
  models/tt_dit/tools/diffvae_bench.py:756; LTX is stopped, do not touch).
- Sequencer `t1143-seq` (detached from run 4166; log state/runs/4166/t1143-seq.log, rc t1143-seq.rc) runs
  tt-project/t1143/order-land.txt: `land` (v1nm025.t, default path on dc9000fec710), `e2` (h3.d = arm E), then the split
  dx, dg, df, dq (all off, one put back). FastH3 has a cap of 8 jobs waiting on blx04, ranked across tasks: `land` is
  refused until a place frees ("lint: WARNING cold JIT ... jit-tip missing" in that line is only a warning).
  seq1143.sh `jobs_of` prints nothing while <name>.state is missing: cosmetic.
- Arm D (v1n.d, job 159, ended 06:12 PST): alley 127.9 s (2.23 s a forward), hedgehog 123.1 s.
  Arm C (v1n, job 161, ended 06:22 PST; applied: pins on, all four LoFi): alley 103.8 s (1.78 s a forward), hedgehog 97.3 s.
- CORRECTED reading (seen.json fixed, TABLE.txt and page rebuilt): the served ErosMax full alley clip is the same picture
  as arm C (served has 245 frames, mine 243: served frame 218 = my 216). Its face has glasses, nose, mouth. What I read
  as a smear is a scooter that covers her around frame 120 in every arm. So the defaults do NOT cause an alley smear.
  My 06:22 PST notify and note and the 06:25 PST progress said they did; the 06:33 PST notify, note and progress
  correct it.
- What the four defaults cost (same noise): hedgehog sharpness share C 0.80/0.74/0.74/0.69/0.78 (f0,f2,f8,f24,f120)
  against D 0.86/0.82/0.83/0.79/0.84; a slightly cleaner face (eyes) on the alley in D. Pair C vs D: alley 18.3 dB
  (another picture from frame 0), hedgehog 30.1 dB. About +24 s a clip.
- What they do not explain: v1n is soft from a start frame with the defaults off (0.79-0.86; base H3 full served
  1.06-1.71; Sulphur 3 tree defaults 0.94-1.21, S3-d of #1140 1.04-1.45 with SDPA hifi4, one notch above my d arm).
  B (v1nm025.d) 0.84/0.77/0.78/0.74/0.80: the 0.25 Mystic fuse adds a little softness, it is not the cause.
  By RULE.txt line 5 neither B nor D is a baseline on the hedgehog; "the Mystic fuse is the cause" does not hold.
- Card (data/t1143/tmp/card2/, untrusted): v1n = 10Eros_Max_h3_hybrid_beta5 is the non-turbo build (the TURBO file is
  10Eros_Max_h3_TURBO-hybrid_beta5); "raw version is non-turbo for use with pika or other turbos"; no full-steps
  recipe (sampler, steps, shift, guidance) on the card. Other non-turbo files: 10Eros_Max_raw_v1.0_ref2va.safetensors
  (40222933832 bytes, reference-picture layout, needs a bring-up), 10Eros_Max_h3_raw_beta7_int8 (int8 only).
- Sulphur note d28cef9286022991 sent (asks which file "ErosMax full" should serve).

## State 06:50 PST 12-02 (run 4166) — read this first on wake
- Fix commit is now **09d9d8753dce** (rebased onto origin/ltx-rt 07d96d4d2f21, message reworded to the corrected
  evidence; code unchanged, range-diff shows only the message). NOT pushed. 102 added lines. Pre-rebase head kept as
  local ref `refs/t1143/land-pre-rebase` (dc9000fec710). Head: 23 passed (state/runs/4166/out/clip-10.log); parent
  07d96d4d2f21 with the head's test file: 8 failed, 15 passed (out/clip-12.log; tree copy out/parent-src).
  `ttp checks --target origin/ltx-rt` on 09d9d8753dce: detached job checks1143c (state/runs/4166/checks1143c.rc, .log).
  Commit with `SKIP=check-models-do-not-import-tests` (hook fails on the untouched LTX file diffvae_bench.py).
- Landing-head device run: job 177 (`land`, label v1nm025.t) renders tree copy dc9000fec710, the pre-rebase head. It
  differs from 09d9d8753dce only by the landed 07d96d4d2f21 (VAE encoder float32, 4 lines in pipeline_minimax_h3.py).
  Read it as the default-path run and say that difference in the hand-off. Expect: applied "pins off / HiFi2", clip
  about equal to arm B (same noise), device seconds near B's 145.9 / 127.3 s.
- Push only after job 177 is read: if origin/ltx-rt moved again, rebase, rerun the test file and the checks; then
  `ttp push --detach`, `ttp note "landed: <sha> ..."`, `ttp note --to sulphur "... [Authored by AI]"` (commit, the four
  env switches MINIMAX_H3_AGMM_MODE / _QKV_MM_FIDELITY / _FF_UP_MM_FIDELITY / _SDPA_MM_FIDELITY, seconds before and
  after: A 103.6 / 97.8 s, B 145.9 / 127.3 s; C 103.8 / 97.3 s, D 127.9 / 123.1 s).
- Sequencer is now `t1143-seq2` (order file tt-project/t1143/order-split.txt; log state/runs/4166/t1143-seq2.log, rc
  t1143-seq2.rc): `land` (adopted job 177, 9th in line at 06:48 PST), `e2` (h3.d = arm E, both scenes), then the split
  dx, dg, df, dq on the hedgehog clip only (on the alley any switch gives another picture, 18-20 dB, so it cannot
  attribute). Each chain runs its own post step (<name>.post.log) and rebuilds the page.
- Arm A (v1nm025 tree defaults, job 164, ended 06:36 PST; same noise as B; applied pins on, LoFi): alley 103.6 s
  (1.79 s a forward), hedgehog 97.8 s. Hedgehog sharpness share 0.78/0.70/0.70/0.65/0.70 (f0,f2,f8,f24,f120) against
  B 0.84/0.77/0.78/0.74/0.80. Pair A vs B: alley 20.5 dB (another picture from frame 0), hedgehog 29.2 dB.
  Alley face at frame 216: A smudged, B eyes, nose, mouth (crops/woman-f216-v1nm025-a-v1nm025-d.png). One seed.
- SECOND CORRECTION: an earlier reading said the served Mystic full alley clip "smears leaves and planks". With arm A
  beside B both have leaf and plank detail. seen.json fixed; the 06:41 PST notify says so.
- Receipts: `ttp obligation --milestone <key> receipt o426 "<evidence>"` (flag before the action). one-finetune-full
  filed 06:43 PST (Sulphur 3 is the working full-steps finetune).
- Conclusion so far: the four speed defaults are a small part (0.06-0.10 sharpness share, a smudged face on one seed,
  for 24-42 s a clip). v1n and v1nm025 stay soft from a start frame with them off; the Mystic fuse adds little. Cause
  of that softness not found; follow-ups: reduced CPU reference with the authors' code, bring-up of
  10Eros_Max_raw_v1.0_ref2va.safetensors.
- Still open on wake: read job 177, arm E, the four split clips (post, method, seen.json, table, page; notify each,
  clip paths first), RULE.txt line 5 against arm E, 6 s step-cache pairs (not started; say so), final TABLE.txt, page,
  conclusion, final `ttp obligation receipt o426`.

## State 07:50 PST 12-02 (run 4182) — read this first on wake

Order message id 2483 (06:13 PST) came first in this run.
- Item 1 answered: notify queued (text: state/runs/4182/notify-switches.txt), sulphur note 544a12e7d65a37da (text:
  state/runs/4182/note-sulphur-switches.txt). The four switches are right on ltx-rt 9cf21b09f31b and are read only
  when the DiT is built (worker start or model swap, not per request): `MINIMAX_H3_AGMM_MODE=accurate`,
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`.
  Cost of all four off, from job logs only: 8 forwards on a 10 s clip, ErosMax low-step file (task #1125, jobs 155
  and 165, /home/smarton/fasth3/private/turbo-sampler/clips/index.jsonl): full attention 1.81 -> 2.29 s a forward,
  14.5 -> 18.3 s (+3.9 s); with Sol attention (3 dense + 5 sparse) 11.8 -> 14.4 s (+2.5 s). 50 steps: 1.78 -> 2.23 s
  a forward, 97-104 -> 123-128 s a clip (jobs 164/161 against 152/159). Each switch alone: no number yet (split jobs).
- Split, one off at a time (the user's words): new arms og (AGMM accurate), oq (to_qkv HiFi2), of (FF-up HiFi2),
  ox (ring SDPA HiFi2); the other three are named LoFi/balanced at load, so the arm is the same on a tree with or
  without the fix. Labels `v1nm025.<arm>`, tokens `alley-10-f49-<arm>-s6` and `ex4s-10-f49-<arm>-s44`, one job each,
  on tree b6a097564b9a (the tree of arms A and B: A = all on, B = all off).
- Job 177 (queued as the landing run `land`, v1nm025.t on dc9000fec710) was given to arm ox:
  `tt-project/t1143/label.v1nm025.t` (4 lines: label, plan, optional plan, commit b6a097564b9a; run1143.sh takes a
  commit on line 4 now). `land.state` -> `land.state.given-to-ox`; `ox.state` = `ox.1 job 177`.
- Sequencer t1143-seq2 stopped (`ttp detach --stop`); new one: **t1143-seq3** (run 4182, rc
  state/runs/4182/t1143-seq3.rc, path also in tt-project/t1143/seq.rcpath, which wait1143.sh reads), order
  tt-project/t1143/order-split2.txt: ox (job 177), og (job 189), of, oq, then `tl` (the default-path run of the fix,
  v1nm025.t on tree copy dc9000fec710, kernel cache jit-tip is cold: its first job may keep no clip), then `e2`
  (h3.d = arm E). seq1143.sh no longer waits for an adopted job to end before it starts the next line.
- Receipts refiled on o426 at 07:40 PST: milestones mystic-full-pair and mystic-full-pair-0600 (corrected text);
  progress at 07:40 PST (next due by about 09:40 PST).
- Root commit of the drivers: 6b857107139f (tp-commit).

### Next step on wake
1. Read each split arm when its chain ended (`<arm>.done`, `<arm>.results`; clips exported by the chain into
   /home/smarton/fasth3/private/full-steps/clips/v1nm025-{alley-10-f49,ex4s-10-f49}-<arm>-s{6,44}.mp4):
   `fasth3-cpu python -I tt-project/t1143/post1143.py --measure` / `--pair` against arm A (`a`) and arm B (`d`),
   look at the woman's face at frame 218 and the hedgehog sharpness share (A 0.65-0.78, B 0.74-0.84). The arm that
   comes out like B names the default that does it. `ttp notify` the minute each is read, clip paths first; device
   seconds of the arm from its job log (step_s) give the cost of that switch alone: send it to the user and sulphur.
2. Give the split result to the new pairs task by `ttp note` (the worst low-step pair's split is that task's).
3. Landing: when `tl` has kept its clips and they match arm B's reading, push 09d9d8753dce if origin/ltx-rt is still
   07d96d4d2f21 (else rebase, rerun models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py and
   `ttp checks --target origin/ltx-rt`), `ttp push --detach`, `ttp note "landed: ..."`, note to sulphur.
4. Arm E, RULE.txt line 5 against it, TABLE.txt, page, conclusion, final `ttp obligation receipt o426`.
   6 s step-cache pairs: not started. Disk: delete regenerable files of finished builds in
   /home/smarton/fasth3/data/t1143 (look first, literal paths).

## State 08:15 PST 12-02 (run 4191: f302 answer, arm ox read)

- Update of 07:40 PST acted on. f302 answer (from code only) sent: notify queued for the user (full text
  state/runs/4191/notify-f302.txt; over 2000 characters, so the alert is cut after a whole sentence), sulphur note
  28dc8e7c57a4e1a0 (state/runs/4191/note-sulphur-f302.txt). The four reach the DiT on f302: serving release
  c75421de8 sets them in the worker env at start (ltx_server/config.py:2201) and into os.environ before
  `p._build_transformer()` at a swap (hotswap.py:1143 and :1315; worker.py:6134 keeps them); serving passes no
  `agmm_mode`. On served ltx-rt 9cf21b09f31b they are read at agmm_config.py:110,
  transformer_block_minimax_h3.py:157 and :182, attention_minimax_h3.py:224 (SDPA also per request at
  pipeline_minimax_h3.py:3727). No log line at build prints them; the proof is the built model
  (`b = pipeline._transformer.transformer_blocks[0]`: `b.attn.sdpa_matmul_fidelity`,
  `b.attn.qkv_compute_kernel_config.math_fidelity`, `b.ff1_compute_kernel_config.math_fidelity` HiFi2,
  `next(iter(b._ff1_pins.values())).compute_kernel_config.fp32_dest_acc_en` True), as drive_t1143.py `_applied` reads.
- Cost from logs (no timing run): steady forward 1.79-1.82 s at tree defaults, 2.26-2.31 s with defaults off
  (+0.47-0.49 s; 90 -> 113 s denoise over 49 forwards). Arm 'defaults off' also sets step cache 0 and AdaLN
  precompute 0 at load, Sol attention 0 and low-res steps 0 per request; only the AdaLN precompute differs from arm a
  at 10 s. The four's own share is all of it within noise (task #1125's pair with only the four off: 1.81 -> 2.29 s).
- Arm ox (ring SDPA HiFi2 alone, job 177, chain done 08:00 PST) read and sent (state/runs/4191/notify-ox.txt):
  device 119.976 s alley / 114.465 s hedgehog; median forward 2.124 / 2.173 s (A 1.786 / 1.820, B 2.256 / 2.311):
  +0.34-0.35 s a forward, about 70% of the cost. Hedgehog sharpness f0/f2/f8/f24/f120: ox 0.82/0.75/0.76/0.70/0.77,
  A 0.78/0.70/0.70/0.65/0.70, B 0.84/0.77/0.78/0.74/0.80. Static hedgehog text/leaves: ox 0.155/0.145,
  A 0.191/0.177, B 0.139/0.135; alley plants/wall: ox 4.863/5.718, A 4.047/4.952, B 4.949/5.825. PSNR from frame 24:
  alley ox-a 19.99 dB, ox-d 22.82 dB; hedgehog ox-a 28.47 dB, ox-d 32.62 dB. Alley face crop f216: eyes, nose, mouth
  as in B; A smudged (one seed, pose differs). Reading: ring SDPA LoFi is the main one of the four.
- crops.json has entries for the ox/og/of/oq/t tokens now (woman 760,380,224,256; reel 448,192,448,384).
- Post-processing command that works (line 290's `fasth3-cpu python -I` form fails: taskset finds no `python`):
  `cd /home/smarton/fasth3/tt-metal/tmp && /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
  /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1143/post1143.py
  <--measure|--method|--pair A B|--crops|--page|--table>`.
- Queue 08:10 PST: og job 189, of job 190 wait on blx04; oq and e2 are refused by the lint while 8 FastH3 jobs
  wait (the sequencer t1143-seq3 retries by itself); tl not submitted. origin/ltx-rt still 07d96d4d2f21.
- Progress on o426 at 08:12 PST (next due by about 10:10 PST).

### Next step on wake
1. `bash tt-project/t1143/wait1143.sh og of` exit 0: read og and of as ox was read (--measure, --method,
   --pair `<arm>` against a and d for both tokens, --crops, look at the alley face crops f216, renders.jsonl
   median step_s), notify each (under 2000 characters, clip paths first), sulphur note with the per-switch cost,
   `ttp note` for task #1150. Then oq the same way.
2. tl -> landing of 09d9d8753dce as in the 07:50 section (task #1125 may land the same
   `policy.PRUNED_SPEED_DEFAULTS_OFF` first: rebase, rerun the test file and `ttp checks --target origin/ltx-rt`).
3. Arm E, RULE.txt line 5, TABLE.txt, page, conclusion, `ttp obligation receipt o426`. 6 s step-cache pairs: not started.

## State 09:30 PST 12-02 (run 4200: arms og and of read, fix redone on the tip) — read this first on wake

- Split so far (Mystic full v1nm025, same start noise; seen.json, TABLE.txt hold the readings):
  ring attention matmul alone (ox, job 177) brings the face back, +0.34 s a forward; all-gather pins alone (og, job 189)
  and FF up alone (of, job 190) leave the face smudged, +0.05 s a forward each. to_qkv alone (oq) is job 200, in line.
  Sent: notify for og/of, note for task #1150, note 239d7381d581c42a to sulphur, progress on o426 and o439.
- ltx-rt moved to 946933ca6e94 (task #1125: `policy.PRUNED_SPEED_DEFAULTS_OFF = ("v1t",)`, stem-keyed). The fix was
  redone on it: commit b45985bcd6bd0c3888e09d7e7d698d3e7a78912e on the -land branch (12 added lines: stems v1n, v1nm,
  v1nm025 join the tuple; 3 new cases in test_sol_schedule_minimax_h3.py fail on 946933ca6e94 and pass on the head).
  The old fix 09d9d8753dce is superseded (local branch t1143-old-fix-09d9d875, may be deleted).
- `ttp checks --target origin/ltx-rt` on b45985bcd6bd: 4 checks passed (run 4200 checks.log, checks1143d.log).
  A read-only review by a subagent: pass (only use site pipeline_minimax_h3.py:2051; flags still override both ways).
  Its remark: the step cache defaults of these three files (policy.py:286-297) stay on and were not judged again.
- CPU test by hand needs the check script's environment (plain pytest fails on `ttnn.comparison`):
  `H=/home/smarton/fasth3/tt-metal/tt-project/harness/checks; FASTH3_TREE_COMPARISON=$PWD/ttnn/ttnn/comparison.py
  PYTHONPATH=$H:$H/subproc python -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures <files>`.
  8 tests of tests/unit/test_minimax_h3_mm_fidelity.py fail in that stand-in environment on the base too (not ours).
- Default-path device run (label v1nm025.t, clips `-t-`): blx04 job 207 was queued with tree dc9000fec710; the file
  tt-project/t1143/label.v1nm025.t (line 4 = b45985bcd6bd...) gives it the tree copy
  /home/smarton/fasth3/data/t1143/tree-b45985bcd6bd (BUILD.wt written by hand: t1140-land build, kernel cache jit-tip,
  cold: the first job may keep no clip; the chain has 3 jobs). spec-tl.txt carries the new commit for the later jobs.
  A job that used the hand-over leaves label.v1nm025.t.used-207.
- Arm E (e2, h3.d) is job 208, behind 207.

## Next step on wake (replaces the lists above)

1. `bash tt-project/t1143/wait1143.sh oq`: read oq (pairs against a and d with post1143.py --pair, --method, --crops,
   median step_s from out/v1nm025.oq/renders.jsonl), one short `ttp notify` (clip paths first), the cost to sulphur
   and to task #1150 by note, `ttp obligation progress o439`.
2. `wait1143.sh tl`: in the job log check the build line shows the pins off and HiFi2 with no switch set, and that the
   job says "label.v1nm025.t gives this queued job ... on b45985bcd6bd"; read the clips against arm d (same build
   settings, so near the same picture). Then, if origin/ltx-rt is still 946933ca6e94, `ttp push --detach` from the
   worktree (else rebase, rerun the test and `ttp checks --target origin/ltx-rt` first), `ttp note "landed: <sha> ..."`,
   the note to sulphur (switches it may drop for v1n, v1nm, v1nm025: MINIMAX_H3_AGMM_MODE=accurate,
   MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2, MINIMAX_H3_SDPA_MM_FIDELITY=hifi2; device
   seconds from job logs, about 98-104 s before and 127-146 s after a 10 s clip), `ttp obligation progress o426`.
3. `wait1143.sh e2`: RULE.txt line 5 against arm E, `--table`, `--page`, the conclusion, `ttp obligation receipt o426`
   (milestone one-finetune-full: the Sulphur 3 clips s3-alley-10-f49-d-s6 and s3-ex4s-10-f49-d-s44 of task #1140).
4. The 6 s step-cache pairs were not started: a `continue:` follow-up.

## State 10:10 PST 12-02 (run 4218, after the host reboot of 09:51 PST) — read this first on wake

- ltx-rt moved to e50d1a29a6a1; the fix was redone on it: head **4e1ea29b1714** on the landing
  branch (policy.py: `PRUNED_SPEED_DEFAULTS_OFF = ("v1t", "v1n", "v1nm", "v1nm025")`, 3 new test
  cases; 12 added lines). `ttp checks --target origin/ltx-rt` passed (4 checks, run 4218
  `checks.out`), ponytail lane pass (`ponytail.json` in run 4218, head 4e1ea29b1714).
- Arm oq (to_qkv alone, job 200) is read and sent (notify queued in run 4218). Costs alone in s a
  forward, alley / hedgehog: ring +0.338/+0.353 (job 177), pins +0.049/+0.048 (189), FF up
  +0.045/+0.045 (190), to_qkv +0.014/+0.017 (200); all four +0.47/+0.49 (152 against 164);
  residue 0.024/0.028 unassigned. oq: alley f216 face blotchy with eye patches, nose, mouth;
  hedgehog as arm A (sharpness share 0.79/0.66/0.72). seen.json, TABLE.txt and the page hold oq.
- The reboot expired jobs 207 (tl) and 208 (e2). Relaunched: sequencer `t1143-seq4` (run 4218,
  `seq.rcpath` points at its rc) with `tt-project/t1143/order-land2.txt`: tl = job 230
  (v1nm025.t on tree-4e1ea29b1714, BUILD.wt t1140-land, kernel cache jit-tip copied from
  data/t1140/jit-tip), e2 = job 231 (h3.d, arm E). The stale `label.v1nm025.t` was renamed
  `.stale-job207-expired`.
- GitHub ssh from blx04 has no key since the reboot (`no such identity ... id_ed25519_mac`,
  `Permission denied (publickey)`): `git fetch origin ltx-rt` and `ttp push` fail until the agent
  is back. No key handling of ours.
- Ledger: blx04 changes 6968 (data/t1143) and 6969 (private/full-steps). Root commit 0742641d27c5
  holds order-land2.txt.

## Next step on wake (replaces the lists above)

1. `bash tt-project/t1143/wait1143.sh tl e2`; read `tl.state`, `e2.state`, `tl.post.log`.
2. tl (job 230): in the job log check the build line shows pins off and HiFi2 for the three
   matmuls with no switch set; read the two t clips against arm d (`post1143.py --pair`), clip
   paths first in one short note; device seconds before (arm a, jobs 164) and after from the logs.
3. Then `git fetch origin ltx-rt` (rebase and rerun checks and the ponytail lane if it moved),
   `ttp push --detach`, `ttp note "landed: <sha> ..."`, the note to sulphur (commit, the four
   switches it may drop for v1n, v1nm, v1nm025, device seconds before and after, the to_qkv
   result), `fasth3-gap-row` does not apply (no speed gain).
4. e2 (arm E): RULE.txt line 5 against arm E, `--table`, `--page`, the conclusion (which of A-E
   look right), `ttp obligation receipt o426` and progress/receipt on o439.
5. Not started: the 6 s step-cache pairs (a `continue:` follow-up).

## State 10:15 PST 12-02 (run 4226: woken by the 09:35 PST update, nothing new to read yet)

- The update's steps were already done by run 4218 (oq notify, sulphur note 239d7381d581c42a).
- 10:13 PST: job 230 (tl) place 2, job 231 (e2) place 3 behind running job 228 and quad's 229;
  sequencer t1143-seq4 alive. Head 4e1ea29b1714 on the landing branch, origin/ltx-rt (last
  fetched) e50d1a29a6a1.
- GitHub ssh still down at 10:14 PST (no ssh agent: SSH_AUTH_SOCK unset). Filed as this task's
  standing user step (`ttp notify --step credential`, check: `git -C <root> ls-remote origin ltx-rt`).
- "Next step on wake" above is unchanged. If ssh is still down after tl is read: put the push in
  an `on_pass_cmd` behind that check (worker-waits.md), with the `landed:` and sulphur notes.

## State 10:30 PST (run 4228)

- Woke before the wait was over again (job 230 place 1, job 231 place 2 behind quad's job 229, which ends about 10:42 PST).
- New: `tt-project/t1143/fin1143.sh` (root commit ce83e0b006f9), started as `ttp detach t1143-fin` in run 4228
  (rc `tt-project/state/runs/4228/t1143-fin.rc`). It waits on `wait1143.sh tl e2`, then writes
  `/home/smarton/fasth3/private/full-steps/DIGEST-fin.txt`: per label (v1nm025.t, h3.d, v1nm025, v1nm025.d) the tree,
  load switches, `applied`, render_s and median step_s; the measures of all a/d/t clips; pairs t against d and a on both
  scenes; `--method`, `--table`, `--page`; TABLE.txt; the new crops and clips. Marker `tt-project/t1143/fin.done` (0 = all steps ran).
- GitHub ssh from blx04 still fails at 10:28 PST (user step filed by run 4226). No push is possible until it works.

## Next step on wake (replaces the list above)

1. Read `DIGEST-fin.txt` once. tl (label v1nm025.t): the load row must show no MM switch in `switches` and `applied`
   with pins off and HiFi2 for the three matmuls; rootdir tree-4e1ea29b1714. Look at the t crops (frames 120, 216)
   beside arm d's. `ttp notify` clip paths first. Device seconds: before = arm a job 164 (103.6 / 97.8 s render,
   1.786 / 1.82 s a step), after = the t rows.
2. e2 (label h3.d): judge A-D against E by RULE.txt (never rewrite it), write seen.json entries, rerun
   `post1143.py --table` and `--page` (through fasth3-cpu from /home/smarton/fasth3/data/t1143/tmp, python -I).
3. Landing: `timeout 25 git ls-remote origin ltx-rt` must work. Then `git fetch origin ltx-rt`; if it moved from
   e50d1a29a6a1, rebase the -land branch, rerun the test, `ttp checks --target origin/ltx-rt` and the ponytail lane;
   else copy `tt-project/state/runs/4218/ponytail.json` to `$TTP_RUN_DIR` and `ttp push --detach` from the worktree on
   the -land branch (head 4e1ea29b1714). Then `ttp note "landed: <sha> ..."`, the note to sulphur (commit, the four
   switches it may drop for v1n, v1nm, v1nm025, device seconds before and after, the to_qkv result).
   If ssh is still down: hand off `waiting` on `git -C /home/smarton/fasth3/tt-metal ls-remote origin ltx-rt` with the readings delivered.
4. `ttp obligation receipt o426` and o439 with the evidence; follow-up `continue:` for the 6 s step-cache pairs.

## Run 4232 (10:55-11:20 PST 12-02): landed, judged, told
- Landed: 4e1ea29b1714 on origin/ltx-rt at 11:05 PST (`ttp push --detach`, marker state/pushes/t1143-20261202-190028-2666979.json).
  `landed:` note posted; sulphur note 4635783c0fa49fde (commit, the four switches it may drop, seconds before and after).
- Arm E read (frames 24/120/216, crops) and the fix's default path (job 230) read; four entries added to seen.json;
  TABLE.txt and pages/index.html rebuilt.
- /home/smarton/fasth3/private/full-steps/VERDICT.txt: A-D and the default path judged line by line against E by
  RULE.txt (rule not rewritten). Result: the speed defaults (ring attention matmul) smudge the face and add change
  per frame; the softness on the start frame is in the v1n file at base H3's recipe (B and D miss line 5 with every
  default off). No ErosMax arm passes every line, so by the rule neither is a full-steps baseline; base H3 full is.
- Receipts: o426 (and its three milestones), progress on o439. User notified (queued to the end of the run).
- Nothing left for this task. Follow-ups named in result.json of run 4232: the 6 s step-cache pairs (never started);
  why v1n is soft at 50 steps on a start frame (a short CPU reference with ComfyUI, SIZING.txt).
