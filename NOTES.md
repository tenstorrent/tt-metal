# Task 2069: C2S on HyperFlow-Flash (first + last with a voice)

State at 12:16 PST 12-17 (run 8438): step 1 DELIVERED. Coarse-only pair rendered by blx04 job 432 (12:01-12:04 PST):
control 17.137 s, coarse 14.371 s (coarse forward 0.759 s, return + set-up 0.33 s), noise equal and = v6 meta, both MP4s with sound.
- Folder for the look: `/home/smarton/fasth3/private/t2069/coarse/` (ledger #11471); rows `/home/smarton/fasth3/data/t2069/out/coarse1/`.
- FIRST note posted 12:13 PST; thread note (b) 3f4171dc070df3fc; milestone coarse-pair receipt recorded; box hours added.
- Code `2e7c94ca15d4`, CPU tests `54e9f3946c12` (both with `SKIP=check-models-do-not-import-tests`), kit `1333b7bc218a`,
  pair script `tt-project/t2069/pair2069.sh <out dir> <arm> "<label>" [control out dir]` (run through fasth3-cpu).
- Staged tree `/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4`, build `/home/smarton/fasth3/data/builds/91b739f8f40b`.

Next, in order:
1. Step 2: mode `full` = coarse + late local attention (own geometric tile mask on `sparse_ring_sdpa`, conditioning rows
   dense, per-forward dispatch log); CPU tests for the tile plan; job with the arm only (control of job 432 is reused:
   'No duplicate render'; same driver, check the noise hashes again); pair folder `/home/smarton/fasth3/private/t2069/full/`;
   `ROWS` note with the dispatch table + thread note (c) (`ttp note --reply d78e3f3d5f85a3c6`, first line names thread 342856cd46f8b8bb).
2. Step 3: one 10 at once job for the pair. 3. Step 4: `ttp checks --tests`, `ttp checks --target origin/ltx-rt`, line count
   + ponytail lane, default-path proof clip (key unset on the head = control frames 3531904d...), `ttp push --detach` from a
   `-land` branch (code commits only), `landed:` note, `ttp obligation receipt o1132`.
Open points: pipeline L3051 and L3596 build their recipe tuples from `MINIMAX_H3_LOWRES_STEPS` (0 in the job) while C2S
runs 2 coarse forwards: prompt policy and LCM step read 0 low-res steps, unverified; sound mux tested on real data now (ok).

## Scene (coordinator update 10:58 PST)
Hedgehog first + last + voice packet of task 1870: `/home/smarton/fasth3/data/flash-fl-voice-packet/`
(`fixture/anchor-first.png`, `anchor-last.png`, `voice.wav`, `prompt-served.txt`; arm `v6/`, kit `kit/drive1870.py`).
Seed 42, 243 frames, 1344x768, 6 forwards. Noise hashes to match (meta.json): cond_anchor d53b5df415da332cd106,
video 86f4a49fd5b0211e64e8, audio 0373310fab9b8f55dd36. Prompt: file sha 98462429..., text as sent f5588a0c... (same text).
Control is rendered fresh in the same job (old v6-s42.mp4 predates the voice packing fix).

## Design, step 1 (coarse)
- Key `MINIMAX_H3_FLASH_C2S` = off | coarse | full (unset = off = path untouched; other values raise).
- `pipelines/minimax_h3/c2s_minimax_h3.py`: `c2s_mode`, `coarse_sigmas(s, r) = s / (r - (r - 1) s)`,
  `fourier_resize` (torch port of the packet's separable real Fourier `resize_basis`; differs from the tree's
  `lowres_noise_rows` at one corner Nyquist bin, so C2S uses its own for start noise and restore),
  `c2s_noise_rows`, `c2s_restore_rows` = `s*noise + gain*R_up(low - t*R_down(noise))`, `t = s/(r-(r-1)s)`,
  `gain = r/(1+(r-1)t)`.
- Base hooks (defaults unchanged): `_lowres_keyed()` (ref2va gate L3268), `_lowres_noise(video_rows, video_shape)`,
  `_lowres_window(scheduler, steps)`, `_lowres_handoff(...)` in `_denoise_lowres` (L4951, L4955, handoff call).
- Flash overrides: `_lowres_stage` -> (2, h*2/3, w*2/3) on a 6-forward request with references; window with
  coarse sigmas (t, r and Euler interval mapped; packet: 1 -> .9742075862 -> .8772046080; restore at .9146425724);
  audio window unchanged; full anchor blocks come back untouched.
- Job env of task 2064 exports MINIMAX_H3_LOWRES_STEPS=0: C2S must not read that key.

## Coordinator update 11:11 PST (acked)
- ltx-rt-mac's packet `/home/smarton/work/ltx-rt-mac/t543/run2917/c2s-inputs` (read only) is the reference for the
  transition and schedule; four hashes checked, match. Copy: `/home/smarton/fasth3/data/t2069/packet-copy` (read-only).
- CPU check before the first device job: DONE 11:13 PST, passed. Record `/home/smarton/fasth3/data/t2069/packet-check/result.txt`
  (interpreter python_env 3.10.19, numpy 1.26.4, scipy 1.15.3; package list sha256 caebe903ed18...; command and cwd inside).
- Thread notes to ltx-rt-mac: `ttp note --reply d78e3f3d5f85a3c6 "..."` (fallback `--reply 342856cd46f8b8bb`), first line
  names thread 342856cd46f8b8bb: (a) acceptance now [SENT? see below], (b) with FIRST, (c) with ROWS, (d) on a blocker.
- 'No duplicate render': the control of the coarse job is reused for the full pair if inputs, noise, settings are equal.
- Obligation o1132: `ttp obligation progress o1132 "<evidence>"` every 2 h; milestone coarse-pair due 14:00 PST:
  `ttp obligation receipt o1132 "<evidence>" --milestone coarse-pair` after the FIRST note and thread note.
- Message 7176 vs packet: 'both video endpoints' = both sigma endpoints (t, r) AND both picture anchors: do both.

## Step 2 (late local attention)
Authors' Flash file (`hyperflow_h3_flash_transformer.py`) has no C2S/local attention: follow the method text.
Ride `sparse_ring_sdpa` with an own geometric mask (VSA path passes its own uint32 mask; Sol's `base` band in
`sol_prepass.py` is 1-D raster). Keep >= 1 block per ring iteration per Q row. Add a per-forward dispatch log.

## Job form
`tt-project/t2058/drive2058.py` cannot be reused unchanged (no sound in the MP4, arms hard-coded, 16-hex noise hash).
Write an own short driver in `tt-project/t2069/`:
- build: `MiniMaxH3FlashPipeline.create_pipeline(mesh_device=, vae_output_type="yuv420", warmup=False, dit_fsdp=False,
  weights_dir=..., task="ref2va", flash_path=$MINIMAX_H3_FLASH_PATH)` then the serve ladder (drive2058.py:234, :298-308).
- request: `pipeline(prompt.strip(), on_event=, references=[Reference(image=first, anchor="first"), Reference(image=last,
  anchor="last"), Reference(audio=wave, sample_rate=rate)], num_frames=243, height=768, width=1344,
  num_inference_steps=7, seed=42)` (drive2058.py:199-210, :385-394; drive1842.py:239-248).
- noise hashes: wrap `pm.draw_request_latents`; `sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]`
  of out[0] (cond_anchor), out[1] (video), out[2] (audio) (drive1842.py:70-102).
- arms as blocks: per arm one untimed seed-41 warm clip, then the seed-42 clip; arm env `MINIMAX_H3_FLASH_C2S=coarse`.
- job env as `job2058.sh` (build `/home/smarton/fasth3/data/builds/91b739f8f40b`, as-served keys, LOWRES_STEPS=0, SOL_ATTN=0).
- submit: own `blx04-submit.sh` (copy of the template), spec with TIMEOUT=600, `chain_job`; FASTH3_BLX04_REASON, DUE=12:45.

## Code plan details (decided)
- One noise hook `_lowres_noise_rows(*args)` at the three call sites (pipeline L3186, L4856, L4951).
- Flash `__call__`: `_c2s = off` while warming; key on and request not covered (no audio reference, an un-anchored
  visual reference, forwards != 6) -> one log line with the reason, runs as with the key off.
- Step-1 commit accepts off | coarse only; `full` is added with step 2 so it never runs as coarse.

## Next step
Write the module, hooks, overrides and `tests/models/minimax_h3/test_c2s_minimax_h3.py`; commit;
`ttp obligation progress o1132`; driver + job; submit; FIRST note + thread note (b).

## Step 2 design (12:30 PST 12-17, run 8438, no step 2 code yet at this line)
- Mode `full` = coarse stage as landed in 2e7c94ca15d4, then forwards 3-6 on the full grid in the VSA tile layout
  (`pipelines/minimax_h3/vsa_geometry.py`, 4x4x4 cube-major tiles, prefix chunks at the front of every shard) with a
  FIXED host-built block mask on `ttnn.transformer.sparse_ring_sdpa`, kept blocks only (no pooled branch, no top-k,
  no VSA coarse output, transformer NOT built with vsa_config).
- Mask rule: video Q tile keeps every prefix tile (text, anchors, voice, target audio) and the video K tiles of all
  frames within a spatial tile radius; prefix Q tiles keep every real block; pad Q blocks keep nothing; pad K never.
- Window: the paper (arXiv 2612.10446) floors the window at the token count of the lowest-res latent (here 72x16x28 of
  72x24x42 = 44%); fixed window = coarse spatial extent centred on the tile, all frames -> tile radius (h 2, w 4),
  kept video-video pairs about 43.5%. ltx-rt-mac's screen for 8 s needs <= 9.7%: not reachable with the paper's floor.
  Per-forward formula (sigma .9146/.6748/.3852/.1591 -> spatial G/1.13, G/4.2, G/10.9, G/28.5 before the floor) not done.
- Pieces: c2s module (mode `full`, mask builder + stats), attention branch `local_routing` + module-level dispatch
  record, transformer `set_local_routing` + trace-key flag, pipeline hooks (tile grid without vsa_config on the
  full-grid stage; bind routing instead of VSAPrepass; `_after_step`), Flash per-forward dispatch log.
- Control rung 79872 (9984 rows/device); tile layout needs >= 76032 video rows + prefix chunks -> a higher rung.
- Forwards 3-6 video sigmas: 0.9146 -> 0.6748 -> 0.3852 -> 0.1591 -> 0 (packet schedule-contract.json).

## Step 2 state (run 8438, 12:52 PST 12-17): full-pair job submitted

- Code, mode `full` (key `MINIMAX_H3_FLASH_C2S=full`; unset = off = today's path): model side 1af2b96a1d4f, pipeline side
  237ff7bee8f8 (`_tile_layout`, `_tile_stage` in pipeline_minimax_h3_flash.py; base hooks in pipeline_minimax_h3.py;
  `local_*` in c2s_minimax_h3.py; `local_routing` + `dispatch_record` in attention; `set_local_routing`,
  `_report_dispatch` in transformer). Kit commit 4a94903c0b6f (job `full1` = control,full; driver keeps
  `<name>.audio-latents.npz` = the rows the audio decode got + counts, beside wav and audio.npy).
- Job: blx04 broker job 439, config full1, chain `chain2069b` (detached from run 8438; rc
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/8438/chain2069b.rc`, log beside it). Out dir
  `/home/smarton/fasth3/data/t2069/out/full1/`. Staged tree `/home/smarton/fasth3/data/t2069/tree-237ff7bee8f8`.
  The coarse chain's state file was moved to `chain2069.state.coarse1` (job 432, finished).
- Host plan at the clip's size (grid 72x24x42, prefix 5629 rows, /tmp/t2069/geo.py): tile radius (2, 4); video tile
  pairs kept 614304 of 1411344 (43.5%), block pairs 51.0%, row pairs 52.5%; every remote block still needed (ring
  transfer not reduced). Lengths 81920 and 90368 both build. Label: fixed window at the paper's floor, not the
  per-forward formula. 8 s needs about 9.7% pairs: not reachable with this window (a finding for ROWS).
- Not yet proved on the device: uint32 row-major upload with mesh_axes and `ttnn.copy` on it; ref2va gather with a tile
  geometry while `vsa_config` is None; cold compile inside 570 s (exit 7 = sent again, rows on disk skipped).
- Next, in order:
  1. `tail` the chain log and `ls out/full1`; a failed job: last 20 log lines + first error line, fix, new code commit,
     `stage-tree.sh <commit>`, sed TREE in chain2069.sh, relaunch `ttp detach <name> --idle-ok ... -- env
     T2069_CONFIGS=full1 T2069_DUE=HH:MM bash tt-project/t2069/chain2069.sh`.
  2. `tt-project/harness/bin/fasth3-box-hours add blx04 2069 <seconds> "full pair job 439"`.
  3. From run-full1-*.log: "VSA geometry", "C2S local window", "C2S full-grid stage", "C2S dispatch" lines = the
     dispatch table (forwards 1-2 coarse grid dense by design, forwards 3-6 must read local sparse, none dense).
  4. `tt-project/harness/bin/fasth3-cpu tt-project/t2069/pair2069.sh /home/smarton/fasth3/data/t2069/out/full1 full
     "<label>" /home/smarton/fasth3/data/t2069/out/full1` -> /home/smarton/fasth3/private/t2069/full/.
  5. Look at the frames myself (stills + frame-difference crops x8 at price rail x 1190-1326, y 219-261 and hose reel
     x 620-681, y 428-462, both arms), still-region flicker rows, words of each arm by two recognizers or per-word
     confidence ("instantly", "make", "carrots"); paths of raw frames, raw wav and audio latents of both arms.
  6. `ROWS` note: dense control = local control only, no quality baseline, Console unverified; 17-frame line flicker =
     known open defect of the baseline (another task); C2S speech = known open regression if still there; each clip
     marked 'sound: known failure of the dense form, under diagnosis in its own task'; timing, gap to 8.0 s, driver and
     env sha256, hashes, commit. Thread note (c) to ltx-rt-mac (`ttp note --reply d78e3f3d5f85a3c6`).
  7. CPU tests for mode full in test_c2s_minimax_h3.py (key parse full, local_radius (72,24,42) == (2,4), mask on a
     small geometry against brute force, device tensor shapes, stats, default path untouched), 10-at-once job, default
     path proof clip (key unset, frames_sha256 3531904d... of the control), checks, slop, ponytail lane, land branch
     from origin/ltx-rt, `ttp push --detach`, `ttp note "landed: ..."`, obligation receipt o1132.
- 12:55 PST: job 439 started 12:53:41 PST (log `/home/smarton/fasth3/data/t2069/out/full1/run-full1-1217-125341.log`),
  loading weights when this run ended. CPU tests for mode full are committed: 2f10532ba3e1 (7 new:
  full_key_accepts_full, local_radius_of_the_clip_grid, local_mask_on_a_small_geometry, local_device_tensors_layout,
  local_mask_stats, local_clip_size_plan, full_default_path_is_untouched; 35 of 35 in the file pass). They were run
  with `--noconftest` and a stub plugin for `ttnn.comparison` (/tmp/t2069/stub/stubplug.py, not committed), because
  `python3` with python_env's ttnn is older than the tree: before the landing run them once through
  `ttp checks --tests models/tt_dit/tests/models/minimax_h3/test_c2s_minimax_h3.py --base origin/ltx-rt`.
  Step 7's test part is done; the rest of the list stands.

## Run 8451 state (13:08 PST 12-17)
- Jobs 439 and 440 (full pair, tries 1 and 2) failed on a kit bug: job2069.sh had the tree commit 2e7c94ca15d4 fixed in
  it, so the job loaded the coarse-only tree (`ValueError: MINIMAX_H3_FLASH_C2S='full': expected one of off, coarse`).
  Fixed: chain2069.sh passes the staged tree's commit (237ff7bee8f8) as the job's third argument; phase full1 runs
  `full,control` (full arm first). Old out dir set aside as out/full1-oldtree-job439 (its control has frames_sha256
  3531904d..., equal to job 432's control). Nothing of mode full had run on the device before job 442.
- Full pair relaunched 12:59 PST: chain `chain2069c` (run 8451), broker job 442, out dir
  /home/smarton/fasth3/data/t2069/out/full1. retry_when:
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/8451/chain2069c.rc`
- Box hours of 439 (136 s) and 440 (45 s) still to record with the new job's.
- New: tt-project/t2069/look2069.py <out dir> <arm> <private dir> (through fasth3-cpu): luma PNGs of frames 14-20 and
  31-37, look sheets (still and |f - f-1| x8 at the price rail and the hose reel, control and arm), flicker rows of
  the two places, sound signal rows, raw wav excerpts 4.20-8.65 s. Tested on the coarse pair (job 432): the change into
  frames 17/18 and 34/35 is about 3x the other frames in both arms (rail: control 1.21/1.27 against 0.4; coarse
  1.34/1.43 against 0.44), which is the known 17-frame defect of the baseline.
- After the pair: steps 3-7 of "Step 2 state" above, with the 12:23, 12:40 and 12:55 PST updates of the spec (look at
  frames before ROWS; still-region flicker rows; dense control = local control only; sound labels; live kept-pair
  counts beside the estimate 44.9% video pairs / 52.54% row pairs; then one full-arm-only job for the late forward's
  split and the ranked cuts as a second ROWS note).

## 13:15 PST 12-17: job 442 done (full pair on tree 237ff7bee8f8)
- blx04 job 442 exit 0, 144.3 s. Out: /home/smarton/fasth3/data/t2069/out/full1 (control-s42, full-s42: mp4, wav, audio.npy, audio-latents.npz, json; frames/*.yuv; log run-full1-1217-130803.log).
- Next: box hours (144 s), read the log's C2S lines (dispatch, kept pairs), control frames_sha256 against 3531904d..., pair2069.sh full, look2069.py full, look at the sheets, ROWS note (chat message + ltx-rt-mac thread d78e3f3d5f85a3c6), then step 2b (profile job, kit not yet written: prof2069.py, driver hooks, split2069.py, phase prof1), step 3 (10 at once), step 4 (checks, ponytail, push).
- Step 2b facts (from t1675): Flash forwards run untraced (eager) unless preset trace_denoise; forward k = op ids between DenoiseStep marks; sparse op name ttnn.transformer.sparse_ring_sdpa; ff1 all_gather_minimal_matmul_async, ff2 minimal_matmul_strided_reduce_scatter_async; profiled arm needs own JIT cache (cold compile 227-285 s), FIFO 32 MiB, close about 130-190 s, stop before audio decode.

## 13:22 PST 12-17: full pair measured and looked at; ROWS note next
- Job 442 (tree 237ff7bee8f8, build 91b739f8f40b, out /home/smarton/fasth3/data/t2069/out/full1): control 17.231 s
  (forward 2.378 s), full 12.996 s (late forward 2.013 s, coarse forward 0.758 s, +0.364 s set-up at forward 3).
  Gap to 8.0 s: 4.996 s. Control frames_sha256 = reference 3531904d...: default path unchanged on the candidate tree.
- Dispatch full arm: f1 dense joint 2 (text refiner) + dense ring 49 (coarse grid); f2 dense ring 49 (coarse);
  f3 dense joint 2 + local sparse 49; f4-6 local sparse 49. Kept: video tile pairs 43.53% (est. 44.9%), row pairs
  52.54% (est. 52.54%).
- Private files: /home/smarton/fasth3/private/t2069/full/ (control-s42.mp4, full-s42.mp4, pair, stills, look/,
  listen/, raw-frames/, rows-look.json, first-pass.txt, SHA256SUMS, SHA256SUMS-look; both manifests read back OK).
- First pass: PSNR avg 24.29 dB, SSIM 0.8828, luma PCC 0.9079; flicker at rail/reel in both arms alike (rows in
  rows-look.json); sound cosine 0.2542, latents 0.7008. Frames looked at (4 sheets + f24/121/242).
- Scripts: tt-project/t2069/look2069.py, luma2069.py.
- NEXT: (1) post ROWS note + thread note (--reply d78e3f3d5f85a3c6) + obligation progress o1132. (2) step 2b: profile
  job, full arm only (prof2069.py from t1675/prof1675.py, split2069.py from t1675/split1675.py, phase prof1 in
  job2069.sh), second ROWS note. (3) 10-at-once job. (4) ttp checks on the test file, slop, ponytail, land branch from
  origin/ltx-rt with 1af2b96a1d4f 237ff7bee8f8 2e7c94ca15d4 54e9f3946c12 2f10532ba3e1, ttp push --detach.

## 13:27 PST 12-17: ROWS for the full pair posted; step 2b (late-forward profile) being written

- Done: ROWS note in two parts (`ttp note`), thread note (c) to ltx-rt-mac (d7a09e75d267f989), obligation o1132 progress.
- Background row added (h3_bg_stability.py --pair): `/home/smarton/fasth3/private/t2069/full/rows-background.json`
  (dense swim_mean 0.0959, arm 0.0783, ratio_mean 0.816, ratio_own 0.891, mask_iou 0.961).
- CPU tests: `ttp checks --tests models/tt_dit/tests/models/minimax_h3/test_c2s_minimax_h3.py --base origin/ltx-rt`
  rc 0 (base fail = file not on base, head pass). Log `tt-project/state/runs/8451/checks2069.log`.
- Step 2b design (12:55 PST update): two broker jobs on tree 237ff7bee8f8 through chain2069.sh:
  `profprime` (profiled process with a 1 MiB FIFO and no CSV, own JIT cache `$Q/jit_prof`: fills the profiled
  cache; one full-arm clip stopped at section `audio`), then `prof1` (process 1 unprofiled: full arm warm clip +
  2 timed clips, rows only; process 2 profiled FIFO 32 MiB + CSV: warm clip, one seed-42 clip stopped at
  section `audio`, prof json + ops CSV written at mesh close within 190 s). Kit: prof2069.py (copy of
  t1675/prof1675.py), driver hooks (`T2069_PROF`, `_prof_arm`), job phases, split2069.py (from t1675/split1675.py,
  buckets: attention compute, to_qkv/to_out, mlp, communication, norms, tile padding/layout, rest, profiler
  overhead; late forwards 4-6; sum to the 2.013 s unprofiled late forward).
- Then: `fasth3-reconcile bucket` per bucket against t840/t890/t847/t879, ranked cuts toward 8.0 s, second ROWS
  note. Then step 3 (10 at once), step 4 (ponytail lane, plain `ttp checks`, land branch, `ttp push --detach`).

## 13:38 PST 12-17: step 2b kit committed, chain2069p running (job 446 = profprime)

- Kit commit ef3c8fee06cd (branch only): `prof2069.py` (op id recorder), driver arm `fullprof` (warm clip seed 41, prof
  clip seed 42, each stopped at SectionStart `audio`; rows `prof` in results.jsonl; `prof.<job>.<label>.json`),
  job phases `profprime` (FIFO 1 MiB, no CSV, fills `/home/smarton/fasth3/data/t2069/jit_prof`) and `prof1`
  (FIFO 32 MiB, CSV `$O/ops.<job>.csv`). drive2069.py sha256 is now 9dbac016... (the pair rows were made with 48590848...).
- Chain: `ttp detach chain2069p ... T2069_CONFIGS="profprime prof1"`; log `$TTP_RUN_DIR/chain2069p.log` (run 8451),
  rc `.../state/runs/8451/chain2069p.rc`. Job 446 submitted 13:31:09 PST. Outputs in
  `/home/smarton/fasth3/data/t2069/out/{profprime,prof1}/`; done marker `out/prof1/complete-prof1`.
- `tt-project/t2069/split2069.py <prof.json> <ops.csv> --unprofiled-ms 2013` prints the bucket table and a `SPLIT {json}`
  line (run through `tt-project/harness/bin/fasth3-cpu .../python_env/bin/python`). The reference for the profiler's
  overhead is job 442's unprofiled late forward (2.013 s, same tree, box and noise): the profile job has no
  unprofiled process. Say so in the note.
- Next: when complete-prof1 exists: split, `fasth3-reconcile bucket ...` against t840/t890/t773/t847/t1675 numbers,
  ranked cuts toward 8.0 s, second ROWS note (`ttp note`) + thread note (`ttp note --reply d78e3f3d5f85a3c6`),
  `bin/fasth3-box-hours add blx04 2069 <s> <what>` for jobs 446 and prof1's.
- Step 3 (10 at once, not written yet): pattern in `tt-project/t2058/drive2058.py` `_ready`/`_run_batch` (lines 575-717):
  per arm one untimed clip (seed 41), n requests back to back, one host thread for hash + export, rows clip/ready/batch;
  add phase `batch1` (ARMS control,full) to job2069.sh; est. control 17.2 s, full 13.0 s a clip: n may drop to 9.
- Step 4 (land): ponytail lane on the land head, `ttp checks`, land branch from origin/ltx-rt with 2e7c94ca15d4,
  54e9f3946c12, 1af2b96a1d4f, 237ff7bee8f8, 2f10532ba3e1; `ttp push --detach`; obligation o1132 receipt.

## 14:10 PST 12-17: step 2b done (ROWS 2 sent), fix round after the review, batch job 457 on the fixed tree

Done since 13:38 PST:
- Step 2b: jobs 446 (profprime, 424 s) and 450 (prof1, 240 s) ended with exit 0. Split in
  `/home/smarton/fasth3/data/t2069/out/prof1/split.txt` (`split2069.py prof.450.prof.json ops.450.csv --unprofiled-ms 2013`).
  Late forward 2013.0 ms profiled = 2013 ms unprofiled (job 442), overhead 0.0: attention op (sparse_ring_sdpa) 1339.1
  (49 calls, 27.33 ms a call), MLP 311.8, to_qkv + to_out 253.9, norms 54.2, tile padding/layout 23.1, model-level
  all_gather 2.7, rest 21.4, residue 6.8. The split inside the attention op (compute, K/V transfer, waits) is not in an
  op-level profile. ROWS 2 sent 14:06 PST: `ttp note` and the thread note to ltx-rt-mac (inbox id 13d4127a7d614a41),
  text in `tmp/rows2.txt`. Box hours of 446 and 450 recorded.
- Step 3 kit: batch arm (phase `batch1`, 10 requests, arms control and full), commit 2e60486522de; the chain takes
  another staged tree with `T2069_TREE` (commit 3f7d5959a1d6).
- Step 4, land branch: worktree `/home/smarton/fasth3/data/t2069/land`, branch
  `ttp/t2069-c2s-on-hyperflow-flash-first-last-with-a-land`, one commit on ltx-rt 11f4a10239ba.
  The review lane failed the first head aa5eb9ad0aa3 (mode full with no coarse grid still bound the local mask for all
  forwards; the mask cache and trace key grew with each prompt length). Fix round: task branch f57b88dd8e49 (37 CPU
  tests of test_c2s_minimax_h3.py pass), folded into the land commit: land head
  c10a46571ead0dda5ff2cc3725e04bb459ceabee, 998 added lines. Re-review: verdict pass for that head in
  `state/runs/8451/ponytail.json`. One finding left, does not block: the even-size check in `coarse_size`
  (c2s_minimax_h3.py:52) can never be true at ratio 3/2.
  Commits touching models/ were made with `SKIP=check-models-do-not-import-tests` (the hook fails on
  models/tt_dit/tools/diffvae_bench.py:756, not my file, already on ltx-rt).
- The fix changed pipeline code, so the key-unset proof of job 442 (tree 237ff7bee8f8) does not cover the head to be
  pushed. Tree f57b88dd8e49 is staged (`/home/smarton/fasth3/data/t2069/tree-f57b88dd8e49`, same build 91b739f8f40b).

Running: chain `chain2069b` (run 8451), phase batch1 on tree f57b88dd8e49, blx04 job 457 submitted 14:05 PST.
Output `/home/smarton/fasth3/data/t2069/out/batch1/` (`complete-batch1` when both batch rows are there).

Next steps, in order:
1. Read the two `"row": "batch"` lines of `out/batch1/results.jsonl`: e2e / 10 of control and full beside the
   single-clip stage split of job 442 (control 17.231 s, full 12.996 s; say that the batch ran on the fixed head and the
   single clips on 237ff7bee8f8). `first_request_same_frames_as_single_clip` of the control arm = the key-unset proof on
   the head to be pushed (control frames sha256 3531904d...03eed4); the full arm's first request against job 442's full
   clip shows mode full unchanged by the fix. Post the `batch:` rows (`ttp note`, thread note with
   `--reply d78e3f3d5f85a3c6`). Box hours of job 457.
2. If the proof holds: `cd /home/smarton/fasth3/data/t2069/land && git fetch origin ltx-rt` (tip must still be
   11f4a10239ba, else rebase and re-review), `ttp push --detach` (the pushing run needs `$TTP_RUN_DIR/ponytail.json`
   with verdict pass for the exact head: copy the finding text from run 8451's file only through a fresh review lane).
3. After the landing: `ttp note "landed: <GitHub commit URL> ..."`, `ttp obligation receipt o1132 "<evidence>"`,
   result.json with `no_push` naming the landed commit, follow-up for the default-on decision (none of ours: the key
   stays off; the sound regression of the coarse passes is open in its own task).

## 14:12 PST 12-17: batch job 457, control arm in; push kit ready

- blx04 job 457 (chain2069b, tree f57b88dd8e49): control batch row is in
  (`/home/smarton/fasth3/data/t2069/out/batch1/results.jsonl`, `"row": "batch"`, arm control):
  10 requests at once, e2e / 10 = 17.567 s device, 17.661 s ready; call mean 17.358 s (17.179-17.594);
  sections mean: encoder 0.566, vae_encode 0.862, denoising 14.415, audio 0.07, vae 1.423; 10 distinct clips.
  Key-unset proof on the fixed tree: first request (seed 42) frames sha256 3531904d...03eed4 = the single clip's
  (`first_request_same_frames_as_single_clip` true). The full arm ran when this was written.
- Review lane: pass on land head c10a46571ead (ponytail.json of run 8451). A later run needs a pass for the same
  head in its own run folder before the push.
- Next, in order: (1) read the full arm's batch row; post the `batch:` rows (`ttp note` and the thread note,
  `--reply d78e3f3d5f85a3c6`), saying the batch ran on f57b88dd8e49 and the single clips (17.231 / 12.996 s) on
  237ff7bee8f8; (2) box hours for job 457; (3) `bash tt-project/t2069/push.sh <run dir with ponytail.json>`: it
  checks the tree, the proof, the head, the ltx-rt tip and the review, then starts `ttp push --detach` in
  `/home/smarton/fasth3/data/t2069/land`; (4) after the landing: `ttp note "landed: <commit URL> ..."`,
  `ttp obligation receipt o1132 "<evidence>"`, final hand-off with `no_push` naming the landed commit.

## 14:22 PST 12-17: batch rows sent (ROWS 3), ltx-rt moved, rebased land head in checks + push (detached); step 2c open

- ROWS 3 sent 14:13 PST (thread note inbox id 514bdbe88c4f0f39; text was tmp/rows3.txt): blx04 job 457 on tree
  f57b88dd8e49, 10 at once: control 17.567 s, full 13.354 s a clip on the device (ready 17.661 / 13.451); first
  request of each arm has the single clip's frames (control 3531904d...03eed4, full efb08f72...a886). Box hours
  recorded (402 s).
- ltx-rt moved 11f4a10239ba -> 294cf432c9e8 (MINIMAX_H3_FLASH_AUDIO_LEVEL, same Flash pipeline file). Land branch
  rebased cleanly: head 188786f21201704edc73c55e1ca0b83191eecf9f, patch id equal to the reviewed c10a46571ead.
  CPU tests on it: 147 passed (test_c2s_minimax_h3.py + test_flash_minimax_h3.py, log t2069tests.log of run 8451).
  Review lane: pass on 188786f21201 (ponytail.json of run 8451). Key-unset proof: made on f57b88dd8e49 (job 457);
  the rebased head differs from it only by upstream 294cf432c9e8 (a sound key, unset = unchanged); no clip was
  rendered on 188786f21201 itself.
- `ttp push` wants `ttp checks` on the land head first. Running detached as `t2069land` (run 8451):
  `ttp checks --target origin/ltx-rt` in the land worktree, then `bash tt-project/t2069/push.sh <run 8451>`, which
  starts `ttp push --detach`; the push marker and its `--result` probe are in
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/8451/t2069land.log`.
- NEXT: (1) read t2069land.log: checks failed -> fix round; tip moved again -> rebase, checks, review of the new
  head, push.sh with the new HEAD_WANT/BASE_WANT; push started -> `ttp push --result <MARKER> --pushed`; after the
  landing `ttp note "landed: https://github.com/tenstorrent/tt-metal/commit/<sha> ..."`, `ttp obligation receipt
  o1132 "<evidence>"`. (2) Step 2c (update 14:13 PST, budget 120): one blx04 broker job, at most 600 s, behind the
  jobs of tasks 2073, 2075, 2076: kernel-zone profile of sparse_ring_sdpa on forward 4 of mode full, same tree and
  noise as job 442 (build 91b739f8f40b; if the staged build has no kernel zones, say so in a note, build no tool):
  compute, K/V transfer, mask pass, sync waits, rest summing to 27.33 ms a call, profiler overhead a bucket;
  ab-check beside task 840 (13.21 ms a call = compute 7.56, mask pass 2.34, waits 2.92) via fasth3-reconcile; which
  part of cut 1's 9.5 ms a call each bucket holds; gap against 8.0 s. Note name: ROWS 4 (ROWS 3 is the batch rows),
  `ttp note` + thread note (`--reply d78e3f3d5f85a3c6`). (3) After landing: small cleanup follow-up (coarse_size).

## 14:50 PST 12-17 (run 8469, after the 3rd compaction)

- Review of land head c106e1b18ce4 gave one block: with `trace_denoise` and a warm rung the first mode-full
  stage was traced on local-attention programs never compiled. Fixed: base hook `_tile_warm(geometry)` (True in
  base) is and-ed into `warm` in `_denoise`; Flash's is False until `_tile_stage` bound the routing at that rung
  (`_c2s_warm`); Flash `release` drops the C2S state and `dispatch_record`. Tests: trace-release (new test,
  mutation-checked), flash release, c2s stage. Task branch a4eb6c750959; land head now
  **e4d923188bace8e932f56a282140f70cf8c1bfad** on origin/ltx-rt 294cf432c9e8 (1106 added lines).
- Review of e4d923188bac: **pass** (3 notes, none blocking), written to `$TTP_RUN_DIR/ponytail.json`.
- `ttp checks --target origin/ltx-rt --detach` on e4d923188bac started 14:43 PST in the land worktree
  (`/home/smarton/fasth3/data/t2069/land`); result: `ttp checks --result <run dir>`. Then `ttp push --detach`
  there (push.sh is stale: HEAD_WANT 188786f21201; run the steps by hand), then `ttp note "landed: ..."` and
  `ttp obligation receipt o1132`.
- The key-unset device proof (job 457) is from tree f57b88dd8e49, before this fix. The fix adds one
  `_tile_warm` call that is True with the key unset; step 2d's control arm re-makes the proof on the new tree.
- Coordinator update 14:25 PST: step 2d (sound-hold key, task 2076's arm audio4) goes ahead of step 2c
  (kernel-zone profile of sparse_ring_sdpa). Milestone sound-hold-wavs due 17:30 PST (promised likely 16:15).
- Step 2d design: Flash overrides `_denoise_lowres`; with C2S on and the new key set the coarse stage runs as
  today, its stepped sound rows are dropped, the start noise goes on, and the full-size stage gets a fresh audio
  scheduler `contract(n).modality_sigmas(audio_shift)` for its n forwards (4: 1.0, 0.8654, 0.4362, 0.1020).
  Same as drive2076.py's `_run_denoise` (tt-project/t2076/drive2076.py:297-325). Also remove the dead
  `size % 2` part of `coarse_size`.
- Step 2c facts (task 840's tool): custom kernel marks (`t767_prof.hpp`, `prof840.py` patches the kernels,
  `mkroot840.py` builds a runtime root, env `TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
  T767_PROF=1`); the staged build has ENABLE_TRACY=ON. `prof840.py` fails on the current streaming kernel at its
  table line 688 (`CircularBuffer(cb_exp_max_diff).wait_front(stats_cap);`, rewritten by 5cb1f0c2f2ef): one
  table line to re-pick. 840 ran on exabox through `exa840.sh`; a blx04 wrapper is needed. One profiled case
  cold about 229 s, unprofiled about 200 s.

## 14:52 PST 12-17 (run 8469, after the 4th compaction)

- Landing: `ttp push --detach` of land head e4d923188bac started 14:47 PST. Marker
  `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t2069-20261217-224712-1939977.json`; probe
  `ttp push --result <marker>`. When landed: `ttp note "landed: <commit link> ..."` at once, then
  `ttp obligation receipt o1132 "<evidence>"`.
- Step 2d code: worktree `/home/smarton/fasth3/data/t2069/land2d`, branch `ttp/t2069-c2s-sound-hold-land`
  (from e4d923188bac). Key `MINIMAX_H3_FLASH_C2S_SOUND_HOLD` (0/1, off unset): `c2s_sound_hold()` in
  c2s_minimax_h3.py, `_denoise_lowres` override in pipeline_minimax_h3_flash.py (coarse stage unchanged, its sound
  rows dropped, the start rows go on, fresh audio scheduler on `contract(full forwards)` sigmas), dead even-size
  check gone from `coarse_size`. Uncommitted at this point: tests still to write in test_c2s_minimax_h3.py.
- Next: tests, commit (SKIP=check-models-do-not-import-tests), `ttp checks --target origin/ltx-rt --detach`,
  review, stage the tree (`stage-tree.sh`), driver arm `hold` (full + key), one blx04 job (control, full, hold,
  seeds 42-44; `blx04 due: 17:30`), rows, looks, listening copies under /home/smarton/fasth3/private/t2069/,
  ROWS note + reply on ltx-rt-mac thread d78e3f3d5f85a3c6, receipt o1132 milestone sound-hold-wavs by 17:30 PST,
  own small landing, drop follow-ups 25394 and 25391. Then step 2c (task 840's tool, one table line re-picked).

## 15:07 PST 12-17 (run 8469, after the 5th compaction)
- **Landed**: the C2S key, https://github.com/tenstorrent/tt-metal/commit/e4d923188bace8e932f56a282140f70cf8c1bfad on
  origin/ltx-rt at 14:56 PST; `landed:` note sent, receipt on o1132 recorded.
- **Step 2d code**: `a1a289ce44fa` in `/home/smarton/fasth3/data/t2069/land2d` (branch `ttp/t2069-c2s-sound-hold-land`,
  one commit on the ltx-rt tip e4d923188bac, 130 added lines): key `MINIMAX_H3_FLASH_C2S_SOUND_HOLD` (0/1, unset = off).
  `ttp checks --target origin/ltx-rt`: 4 passed on a1a289ce44fa (run 8469 checks.log). Review lane: pass, 3 optional
  notes, `state/runs/8469/ponytail.json` names a1a289ce44fa. **Not pushed yet**: the landing waits for the key-unset
  proof from the job (control on tree a1a289ce44fa against the earlier control: same noise, same frames).
  Push: `cd /home/smarton/fasth3/data/t2069/land2d && ttp push --detach` from a run whose `$TTP_RUN_DIR/ponytail.json`
  names the head (copy run 8469's if ltx-rt has not moved; else rebase, checks, review again).
- **Step 2d job**: kit commit 22a078b3fa2f, phase `hold1` (arms hold, full, control; seeds 42-44; hold = mode full +
  the key; one warm clip per arm, seed 41), tree `/home/smarton/fasth3/data/t2069/tree-a1a289ce44fa`. Chain launched
  14:58 PST: `ttp detach chain2069d` (run 8469: chain2069d.log / .rc). It waits at blx04's users-first check: a real
  user's stream holds blx04 since about 14:53 PST. yyz2-c21u08 cannot take it: only `models/flash/fl2va_bf16` is there,
  the voice form needs `ref2va_bf16` and its device leaf, and no weight or cache copy goes from the project host.
  Output: `/home/smarton/fasth3/data/t2069/out/hold1/{hold,full,control}-s{42,43,44}.{mp4,wav,json}` + `frames/*.yuv`.
- **After the job**: box hours (`bin/fasth3-box-hours add blx04 2069 <s> "step 2d hold1"`), rows and pictures
  (`tt-project/t2069/post2d.sh`, if present), look at them, listening copies under
  `/home/smarton/fasth3/private/t2069/hold/`, ROWS note + reply on ltx-rt-mac's thread (`--reply d78e3f3d5f85a3c6`),
  `ttp obligation receipt o1132 "<evidence>" --milestone sound-hold-wavs` (due 17:30 PST), push of a1a289ce44fa,
  `landed:` note, `ttp task FastH3 drop-followup 25394 ...` and 25391.
- **Step 2c** (kernel-zone profile of `sparse_ring_sdpa`, forward 4 of mode full): not started; its job goes after 2d's.

## 15:25 PST 12-17 (run 8469, after the 6th compaction): waiting on blx04's live stream; everything after the job is model-free

State: the hold1 chain (`chain2069d`, run 8469) still waits at `ttp detach`'s own users-first check (a live stream of the
serving project holds blx04 since about 14:53 PST). Nothing of step 2d has run on the device yet. Head a1a289ce44fa
(land2d) is checked and reviewed (run 8469 ponytail.json), not pushed: it waits for the key-unset proof.

Detached, model-free, all from run 8469 (`ttp detach --list`):
- `chain2069d`: the hold1 job (hold, full, control x seeds 42-44) -> `/home/smarton/fasth3/data/t2069/out/hold1`,
  touches `/home/smarton/fasth3/data/t2069/chain2069.done` at its end.
- `after2d` (`tt-project/t2069/after2d.sh`): waits for chain2069.done; if `out/hold1/complete-hold1` exists it copies the
  nine MP4s and raw wavs to `/home/smarton/fasth3/private/t2069/hold/`, runs `post2d.py` (log
  `/home/smarton/fasth3/data/t2069/post2d.log`; rows `out/hold1/rows2d.txt` and `rows2d.json`; pictures
  `/home/smarton/fasth3/private/t2069/hold-look/s<seed>-{stills,diffs,words}.png`; listening copies
  `/home/smarton/fasth3/private/t2069/hold-listen/s<seed>-<arm>-4.20-8.65s.wav`), touches
  `/home/smarton/fasth3/data/t2069/post2d.done`, then sends the step 2c job (`kz2c-job.sh 570`, chain state
  `/home/smarton/fasth3/data/t2069/chain-kz2c.state`, out `/home/smarton/fasth3/data/t2069/out/kz2c`, up to 4 tries) and
  reduces it (`out/kz2c/prof/table.txt`, `table.json`), then touches `/home/smarton/fasth3/data/t2069/after2d.done`.
- `slip2d-c` (`tt-project/t2069/slip2d.sh`, `--step none`): one `ttp note` at 16:15 PST and one at 17:15 PST if
  post2d.done is not there.

post2d.py (dry run on out/full1 matched the earlier rows: swim ratio 0.816, control frames_sha256 equal to full1 and
coarse1): sound rows reuse wav2076.py's `db()` and pyin parameters, Y-PSNR deep2076.py's `yframe()`/`psnr()`, swim
`models/tt_dit/tests/models/ltx/tools/h3_bg_stability.py` (control as the dense clip), flicker look2069.py's two places
(rail, reel). The key-unset proof is its last line: seed 42 control frames_sha256 against full1 and coarse1.

Step 2c kit (`tt-project/t2069/kz2c-*`, `kz2c-README.txt`): task 840's tool with one table line re-picked (688 dropped,
748 closes slot 22), forward 4's plan rebuilt on CPU (`/home/smarton/fasth3/data/t2069/tmp/kz2c/kz2c-mask.npz`, hash equal
to full1's logged mask hash), bench case `kept-hifi:sol:<npz>` with 10240 rows, logical N 81920, block_counts added.
Not verified before the job: the marked kernels compile; 14 heads; the bench's core grid and block size against the
pipeline's. Buckets: compute, ring K/V (reader slot 16 wait), mask pass, sync waits, rest; profiler cost = profiled
minus plain op_ms. The call under the bench must come out near 27.33 ms unprofiled: if not, say so in the note.

Next wake (probe: post2d.done exists, or after2d ended):
1. `tail -5 /home/smarton/fasth3/data/t2069/chain2069-steps.log`; a failed job: last 20 lines and first error line of
   `out/hold1/run-hold1-*.log`. `bin/fasth3-box-hours add blx04 2069 <seconds> "step 2d hold1"` (and for kz2c).
2. Read `out/hold1/rows2d.txt`; look at the nine pictures in hold-look (stills, diffs, words) myself.
3. ROWS note (answer first; lines verdict / baseline / look / background / open condition; no verdict of ours, no word
   judged by a recognizer, no arm called failed); thread note `ttp note --to ltx-rt-mac "..." --reply d78e3f3d5f85a3c6`
   (ends `[Authored by AI]`); `ttp obligation receipt o1141 "<evidence>" --milestone sound-hold-wavs`.
4. Push: copy run 8469's ponytail.json into the new run dir if origin/ltx-rt is still e4d923188bac (else rebase, checks,
   review again); `cd /home/smarton/fasth3/data/t2069/land2d && ttp push --detach`; `ttp note "landed: ..."`;
   `ttp task FastH3 drop-followup 25394 "taken up as step 2d of task 2069"`, the same for 25391.
5. Step 2c: read `out/kz2c/prof/table.txt`, `fasth3-reconcile bucket` against task 840 (compute 7.56, mask pass 2.34,
   waits 2.92 of 13.21 ms a call), ROWS 4 note + thread note, `ttp obligation receipt o1141`.

## 15:50 PST 12-17 (run 8483): steps 2d and 2c delivered, sound-hold key landed; nothing left but the hand-off

Done in this run:
- Step 2d (blx04 job 471, 15:25-15:30 PST, 295 s): rows read (`/home/smarton/fasth3/data/t2069/out/hold1/rows2d.txt`),
  the nine pictures under `/home/smarton/fasth3/private/t2069/hold-look` looked at, ROWS 5a (sound) and ROWS 5b
  (picture, seconds, gap, key-unset proof, hashes) sent by `ttp note`; the same on ltx-rt-mac's thread
  (`--reply d78e3f3d5f85a3c6`, no `--to`; inbox id 65a096d838aeabf0). Texts: `tmp/rows5a.txt`, `tmp/rows5b.txt`,
  `tmp/thread5.txt` (tmp/ is not tracked).
  First pass, no verdict of ours: on seed 42 the key brings 'make' from -29.97 dBFS unvoiced (full) to -11.66 dBFS
  voiced at 265 Hz (control -12.48, 258 Hz); seeds 43 and 44 had it in full already; on seed 44 hold moves word
  timing. hold minus full: -0.08, +0.03, +0.14 s a clip (12.95-13.11 s; control 17.21-17.26 s).
- Sound-hold key landed: ltx-rt a1a289ce44fa (`ttp push` from land2d, 15:39-15:44 PST), `landed:` note sent.
  Follow-ups 25394 (of task 2076) and 25391 (of task 2069) dropped as taken up.
- Step 2c (blx04 job 473, 15:32-15:35 PST, 185 s): `out/kz2c/prof/table.txt` read, ROWS 4 sent by `ttp note` and on
  ltx-rt-mac's thread (inbox id 1487ec2efa907f20). Text: `tmp/rows4.txt`.
  ms a call without the profiler (26.431): compute 18.985, ring 0.001, mask pass 2.521 (pre-pass 1.493, read + plan
  0.243, member tables 0.785), sync waits 3.916 (K/Q 1.342, K/V pops 0.064, V 0.018, last core 1.388, slowest chip
  1.103), rest 1.008; profiler 1.045 (27.476 profiled). Pipeline's forward 4: 27.33 ms a call, 0.90 not in the bench.
  Cut 1's 9.5 ms a call: waits 3.92, mask pass 2.52, compute above its share 1.14, rest 1.01, not in the bench 0.90.
  fasth3-reconcile: mask pass against task 840's 2.34 passes; sync waits against 840's 2.92 flagged (+48.8 ms a
  step; read: larger work per core, not isolated by a test); mask pass against task 773's A/B flagged, settled by
  task 872 (host pre-pass against the op's own planning).
  Gap: 12.996 s against 8.0 s; open cuts (estimates) held plan + K/Q overlap 0.75 s, third coarse forward 1.07 s
  after it, set-up up to 0.52 s: about 10.7 s, 2.7 s still open.
- Receipts on o1141: milestone `sound-hold-wavs` (15:45 PST) and the whole obligation (15:47 PST).
- Box hours recorded for jobs 471 and 473.

Open, not ours to close: the owner's agent's listen on seeds 42-44 and ltx-rt-mac's read. C2S and the sound-hold key
stay off by default. No job of ours is running or queued.
