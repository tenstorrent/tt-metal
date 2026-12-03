# Task 1200 notes (Sulphur 3 + HyperFlow 8: what dissolves the banner)

All times PST. An AI reads stills, crops and difference sheets; nobody watches motion or listens to sound.

## State at 23:20 PST 2026-12-02 (run 4396): paused by the coordinator for user order 2698

- Paused: update of 23:14 PST (user message id 2698, the LightX2V first+last-frame order). No leaf build, no blx04
  job, no CPU reference until `/home/smarton/fasth3/private/urgent-2698-answered` exists. Then take the spec up at
  step 2.
- Nothing of this task ran on the device: 0 blx04 jobs, 0 box-minutes. No weight leaf was built. The CPU reference
  was never started. Nothing was deleted.
- Chain A (`chain1200.sh`, detached as `chain1200`, pid 702912) started 23:14 PST and ended by itself the same
  minute, before any submit: `s3hfc.done` = 13 (input check failed), `s3hfc.ran` and `s3hfc.state` are empty.
  It only read Sulphur 3's transformer files once (page cache) through fasth3-cpu.
  Cause, from `s3hfc.log`:
  `fatal: cannot change to '/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1108-main': No such file or directory`
  The main build tree (tt-metal main ef845e9eb28a, task 1108's) passed `runm1200.sh ... check` about 22:55 PST and
  was gone at 23:14 PST. `git worktree list` no longer has it, and no other checkout is at ef845e9eb28a.
  `tt-project/t1108/build1108.done` and `COMMIT.build` are still there. I did not remove it.
- Broker at 23:17 PST: job 360 running (sulphur), 362 queued (quad); none of mine.
- /home free: 448 G at 22:54, 385 G at 23:06, 384 G at 23:10, 386 G at 23:17 (leaf gate: 380 G).

## First steps when the pause ends

1. Main build: find where a build of tt-metal main ef845e9eb28a is now (`git worktree list`, task 1108's record,
   the urgent task's hand-off). If none: rebuild it in an own worktree on cores 16-31,48-63, then point `W` and the
   build checks in `runm1200.sh` at it. `bash runm1200.sh ef845e9eb28a370e7f7c19f3cba6dd46803dddc5 check leaf` must
   pass before the chain starts.
2. Check origin/ltx-rt's head against `OURS` in `chain1200.sh` (51a4e808fa4c). If it moved: say what differs under
   models/tt_dit, re-run `prep1200.sh`, set the new head.
3. Pre-checks (read only): `fasth3-box-health blx04`, `ttp occupancy blx04 --step test`,
   `ttp machines change list blx04`, `df /home` (380 G for the leaf).
4. Launch chain A:
   `ttp detach chain1200 --resumable --idle-ok "waits on the blx04 broker" -- bash tt-project/t1200/chain1200.sh`
   (leaf, like-main clip, flips if the banner stays, second seed pair; ends with `s3hfc.done`).
5. CPU reference (step 4 of the spec): still to write `ref1200.py` (copy of `t1194/ref1194.py` plus .npy saves)
   and `refrun1200.sh` (from `t1194/refrun1194.sh`; start only with MemAvailable 216 GB or more and task 1188's
   reference ended: no `/proc/*/cmdline` with `t1188/ref1188.py`; floor 60 GB). Launch right after the like-main
   job is submitted.
6. Twin drivers (448x256, 22 frames, per-forward states, main and ours) and, if like-main still changes, the
   first-forward compare: still to write.

## Done so far

- Rule: `/home/smarton/fasth3/private/sulphur3/hf8-cause/RULE.txt`, written 22:45 PST before any job,
  sha256 0565f001f74870fff01b43460f44f38a6cbdd802cf14cb74c08b326fe24111f6, read-only, never rewritten.
- Ledger on blx04: #7116 (data folder `/home/smarton/fasth3/data/t1200`), #7117 (result folder).
- Switch check against both trees (every main setting found has a switch on ours):

  | setting | main ef845e9eb28a | like-main job on ours |
  | --- | --- | --- |
  | dynamic-length path | on (`MINIMAX_H3_DYNAMIC_LENGTH`) | `MINIMAX_H3_DYNAMIC_LENGTH=1` |
  | attention matmul mode | balanced | `MINIMAX_H3_AGMM_MODE=balanced` |
  | to_qkv / FF-up / SDPA matmul fidelity | HiFi2 (hard-coded) | `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` |
  | sparse attention | none | `H3_SOL_ATTN=0` |
  | low-res steps | none | `MINIMAX_H3_LOWRES_STEPS=0` |
  | step cache | none | `MINIMAX_H3_STEP_CACHE=0` |
  | AdaLN precompute | none | `MINIMAX_H3_ADALN_PRECOMPUTE=0` |
  | VAE encoder | bf16 | `H3_VAE_ENCODER_BF16=1` |
  | VAE decoder matmul fidelity | HiFi2 | unset (HiFi2) |

  Flips: f1 `MINIMAX_H3_DYNAMIC_LENGTH=0` (also puts audio trace and the encoder's dynamic length back),
  f2 `MINIMAX_H3_AGMM_MODE=accurate`, f3 the three matmul fidelities hifi4 plus `H3_VAE_DECODER_MM_FIDELITY=HiFi4`.
  Candidate with no switch if like-main still changes: `_mmrs_pin` (only with dynamic length) and whatever else
  differs under models/tt_dit.
- Heads: ours origin/ltx-rt 51a4e808fa4c (differs from job 343's b6a77fd244e6 only in a comment in `policy.py` and
  3 test lines, so job 343 stands as today's all-off leg); main ef845e9eb28a.
- Scripts here, each self-tested on CPU and clean under `ttp killscan`: `blx04-submit.sh`, `runm1200.sh` (main:
  leaf, e42), `runo1200.sh` (ours: lm, f1, f2, f3, d42), `drive_main1200.py`, `drive_ours1200.py`, `prep1200.sh`,
  `post1200.py` (export), `banner1200.py` (banner numbers), `diff1200.py`, `legs1200.py`, `chain1200.sh`.
- Known legs (task 1186, not re-rendered): main job 334 keeps the banner (lowest pcc 0.999); ours all-off
  job 226 = job 343 bit for bit, banner gone from about frame 129 / 125.

## Caps used

blx04 jobs 0 of 10, box-minutes 0 of 90, flips 0 of 3, first-forward compares 0 of 2, notifies 0 of 3.

## Run 4417 (23:52 PST 12-02 to about 00:25 PST 12-03): paused, prep only

- The pause of user order 2698 still holds: `/home/smarton/fasth3/private/urgent-2698-answered` absent at 00:18 PST
  12-03. Nothing submitted to blx04, no leaf built, no CPU reference started, no build, no chain started.
  The coordinator's update (00:10 PST): wait on the marker alone, no clock retry.
- Heads unchanged: origin/ltx-rt 51a4e808fa4c, main ef845e9eb28a. /home 392 G free at 00:18 PST (leaf gate 380 G).
- Repaired: `runm1200.sh` pointed at `worktrees/t1108-main`, which is gone; the chain's first device job (the leaf
  job) runs through it, so its input check would have stopped the chain (nothing submitted). Now it reads the build
  from the first clean worktree at main's commit: this task's own `worktrees/t1200-main` (done file
  `build1200.done`, commit file `COMMIT.main-build`; not built, `build1200.sh` not written: copy
  `tt-project/t1205/build1205.sh` if needed), else task 1205's `worktrees/t1205-main` (read only). Python comes
  from this task's own copy of main's tree, `/home/smarton/fasth3/data/t1200/tree-main-ef845e9eb28a`
  (`prep1200.sh <ltx-rt commit> <main commit>` makes it); the driver is copied into that copy, never into a worktree.
  Checked on CPU: `runm1200.sh $MAIN check leaf` says inputs ok (build t1205-main), collect-only finds 1 test,
  task 1205's worktree stays clean. Risk: task 1205 may remove or rebuild its worktree; then the check fails with
  'no clean build of main' and an own build is the way (`worktrees/t1203-main` is at the commit but not built).
- Step 4 runner: `ref1200.py` = `tt-project/t1194/ref1194.py` plus .npy saves (`noise-<name>.npy`,
  `forward<NN>-x/xa/v/va/timestep.npy`, `final-latents.npy`, `final-audio-latents.npy`, fp32). Compiles; not run,
  not even `--dry` on the Sulphur 3 folder (first thing after the pause: `DRY=1 bash refrun1200.sh`, loads no model).
  Launcher `refrun1200.sh` (from `refrun1194.sh`): r1, `--model /home/smarton/models/sulphur-3/h3-layout`, seed 44,
  448x256, 22 frames, `--lift-min-duration`, output `/home/smarton/fasth3/data/t1200/ref/ex4-s44-f22`, starts only
  with 216 GB available and no other reference of the reference venv running, ends itself under 60 GB.
  Start: `ttp detach ref1200 --resumable --step none -- bash tt-project/t1200/refrun1200.sh` (check `ttp detach`'s
  own options first). The prompt file of task 1124 equals case ex4 in `cases.json` (sha256 f5588a0c87f7, 1215 chars).
- Step 4 twins and step 3b compare, designed, NOT written (`drive_tw1200.py`, `runtw1200.sh`, `cmp1200.py`):
  - base: `tt-project/t1124/drive_t1124.py` + `run1124.sh` (two trees, 448x256; variants e = main, d = ours all-off)
    with task 1188's pieces from `tt-project/t1188/drive_t1188.py`: the 22-frame patch (`policy.validate_num_frames`
    replaced for the short length; main ef845e9eb28a has the same `policy.align_num_frames`,
    `MINIMAX_H3_MIN_NUM_FRAMES`, `validate_num_frames`), the canvas override
    (`pipeline._resolve_explicit_canvas = lambda height, width: (height, width)`), .npy reference noise put in at
    `pm.draw_request_latents` (allow_pickle off), the read-only transformer leaf wrapper.
  - all-off switches on ours: load `MINIMAX_H3_AGMM_MODE=accurate`, the three fidelities hifi4,
    `MINIMAX_H3_STEP_CACHE=0`, `MINIMAX_H3_ADALN_PRECOMPUTE=0`, `H3_VAE_DECODER_MM_FIDELITY=HiFi4`; request
    `H3_SOL_ATTN=0`, `MINIMAX_H3_LOWRES_STEPS=0`; standing `MINIMAX_H3_DYNAMIC_LENGTH=0`, `LTX_TRACED=1`,
    `MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1`. On main HyperFlow passes no `num_inference_steps`; ours passes forwards + 1.
  - per-forward states: simplest is task 1124's recorder (on a `DenoiseStep` event read `pipeline._tt_video.value`
    to the host). For the forward's own input and output, wrap `pipeline._transformer.forward` as `def fwd(**kw)`
    (`video_1BVC`, `audio_1BAC`, `timestep`) and read the output tuple inside the wrapper, before the Euler step
    scales it in place; with `LTX_TRACED=1` on ours the wrapper is bypassed, so that job runs untraced. Not yet run.
  - small-size leaves: `/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3` (audio decoder, text encoder,
    `vae_decoder_t7_h16_w16_pxdenorm`, `vae_encoder_t1_h256_w256_...`); the transformer leaf name carries no
    resolution, so this task's own Sulphur 3 + HyperFlow leaves serve both sizes.
  - authors' layout (seen in `/home/smarton/fasth3/data/t1124/ref-ex4-hf`): the transformer's input is tokens
    `(1, frames x 112 + 112, 96)`, video rows plus the start frame's 112 rows (which end they sit at: match the
    patchified video noise against forward 0's input, where sigma is 1); `timestep` is `[video, audio, condition]`,
    1 - sigma. 22 frames give 7 latent frames.
  - `cmp1200.py`: per forward and per leg, pcc and relative error of the state against the CPU run's, video and
    audio apart; rank the legs; no time field read or printed.

## Caps used (00:18 PST 12-03)

blx04 jobs 0 of 10, box-minutes 0 of 90, flips 0 of 3, first-forward compares 0 of 2, notifies 0 of 3.

## Run 4474 (04:37 PST 12-03 on): the pause is over, both chains and the reference are started

State at 05:30 PST 12-03. Three detached jobs of run 4474 are alive; none needs a model run to go on.

1. Chain a, `chain1200.sh` (state `s3hfc.*` here; log and rc `tt-project/state/runs/4474/chain1200.{log,rc}`).
   - 04:38 PST started; /home 389 G free.
   - Leaf job 417 (tt-metal main, Sulphur 3 + HyperFlow 8 transformer leaf): queued 04:39, ran 04:54-05:04 PST,
     exit 0, 553.4 s on the box. Leaf ok: 535 files, names and sizes 4e8e162e9d0726a9; /home 321 G after it.
     The leaf: `/home/smarton/fasth3/data/t1200/dit_cache-main-s3hf/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`
     (ours' cache dir links to it). It is deleted by a model run, never by a chain, after the last render that needs it.
   - Like-main job 422 submitted 05:06 PST; at 05:23 PST first in line behind job 420 (another project's).
   - After it, by itself: export and banner numbers (`post`), `s3hfc.branch` (stays | changes | undecided), the
     three flips f1 f2 f3 when `stays`, then the second seed (e42 on main, d42 on ours) when its room check passes,
     last line of `s3hfc.results`: "chain a done ...".
2. The authors' code on CPU, `refwait1200.sh` -> `refrun1200.sh` -> `ref1200.py` (log and rc
   `tt-project/state/runs/4474/ref1200.{log,rc}`): started its gates at 05:06 PST; it waits, model-free, for two
   other tasks' references to end and for memory (216 GB wanted, 343 GB there at 05:06 PST). Output
   `/home/smarton/fasth3/data/t1200/ref/ex4-s44-f22` (empty until it starts): `noise-*.npy` at the draw,
   `forwardNN-{x,xa,v,va,timestep}.npy` per forward, `record.json`, `DONE`.
3. Chain b, `chaintw1200.sh` (state `s3hft.*` here; log and rc `tt-project/state/runs/4474/chaintw1200.{log,rc}`),
   started 05:23 PST. It waits for chain a's end, then:
   - only when `s3hfc.branch` is `changes`: the first-forward compare, jobs ffm (main) and ffo (ours set like main)
     at 1344x768 from job 226's noise, latents after every forward kept, then `cmp1200.py`
     (`hf8-cause/main-vs-ours-states-ff.txt`). `undecided` is left to a model run.
   - waits for the reference's `noise-video.npy` and `noise-audio.npy`, then the twins twm (main) and two (ours,
     every switchable change off) at 448x256, 22 frames, from the reference's start noise;
   - waits for the reference's `DONE` (6 h at most), then `cmp1200.py`: `hf8-cause/authors-vs-device.txt`
     (per forward, each leg against the authors' state; which is closer) and `main-vs-ours-states-tw.txt`.
   It counts chain a's jobs with its own (10 jobs, 5400 box seconds for the task).
   **Never start chain a again while chain b runs**: chain a counts only its own jobs.

New files of this run (all in this folder): `drive_tw1200.py` (the driver of the four state-saving jobs: it replaces
the tree's drawn noise by a given one, keeps the latents after each forward as `<NAME>.fwdNN.npy` / `.afwdNN.npy`,
the decode's rows, a record `<NAME>.json`), `runtw1200.sh` (job script: `<commit> <budget | check> <twm|two|ffm|ffo>`;
exit 0 kept, 7 out of time, 3 an input missing), `cmp1200.py` (the CPU compare; reads only .npy with pickle off and
the JSON records; finds how the authors' forward-0 input holds the video by matching it against the saved noise;
tested on made-up arrays in both layouts), `chaintw1200.sh`, `refwait1200.sh`.
Outputs: `/home/smarton/fasth3/data/t1200/out/s3hf.<variant>/`.

Things to know:
- Block outputs are not saved: the two trees' transformer internals differ, and a per-block read-back for
  1344x768 does not fit one 600 s job with one model load. The compare is per forward (8 states a leg).
- `fasth3-cpu` holds one lock a task (`tt-project/state/fasth3-score/cpu.t1200`): the reference, chain a's `post`
  steps and `cmp1200.py` run one after another. Whichever starts first delays the others (the reference is
  sized at about 245 s a forward plus the load). No deadlock; accepted, not steered.
- `runtw1200.sh <commit> check twm|two` exits 3 until the reference's noise files exist: expected.
- Risks of the twins: 448x256 kernels compile inside the job (exit 7 means one more job, the kernels stay);
  tt-metal main at 22 frames is unproven here.
- /home: 389 G before the leaf, 321 G after, 355 G at 05:25 PST (others freed room). The submit check refuses
  under 300 G.

Next model run (when chain a ends): read `s3hfc.results` and `s3hfc.branch`; look at the like-main clip's banner
by RULE.txt (crops at frames 0, 60, 112, 120, 128, 180, 242 against main job 334 and ours job 226; difference
sheets); if a flip names the setting, or the branch is `changes`, send the one `ttp notify` with clip paths;
start TABLE.txt and index.html. Then wait on chain b (`ttp detach --check` on its rc).

## Caps used (05:30 PST 12-03)

blx04 jobs 2 of 10 (417 done, 9.2 box-minutes; 422 in line), flips 0 of 3, first-forward compares 0 of 2,
notifies 0 of 3.

## Run 4492 (05:10 to 05:58 PST 12-03)

- Hold for the message id 2779 order (LCM on blx04): `blx04-submit.sh` exits 75 while
  `/home/smarton/fasth3/private/urgent-2779-rows-out` is absent (commit 5a5cad2e7684). Both chains retry a refused
  submit every 60 s, so they wait by themselves; nothing of ours was cancelled. Job 422 was already in line and ran.
- **Like-main, job 422 (ended 05:47 PST): 'stays', and it is main's clip bit for bit** (raw frames crc32 ef02baeb and
  audio sha256 dc98375e1851da3f, both equal to main job 334's record). It counts by RULE.txt: commit 51a4e808fa4c,
  job 226's noise sha256, prompt sha256 f5588a0c87f7, 9-point grid, shifts 12 and 3, all 8 forwards dense, main's
  switch values (its broker log, line 32 and 97). Both banner windows 0.999 lowest, no mid; crops at 60, 117 and
  200 show the same lettering (an AI looked at them); the difference video equals main's.
  So **'code with no switch' is ruled out**. What is left is one or more of the four settings the all-off leg
  (job 343 = 226) has and main does not: `MINIMAX_H3_DYNAMIC_LENGTH` (0 against main's 1), `MINIMAX_H3_AGMM_MODE`
  (accurate against balanced), `MINIMAX_H3_{QKV,FF_UP,SDPA}_MM_FIDELITY` (hifi4 against hifi2),
  `H3_VAE_DECODER_MM_FIDELITY` (HiFi4 against unset). The dissolving clip is the one with the more exact settings.
  The flips cover the first three (f3 sets all four fidelities, the VAE decoder's too).
- Read tools, new: `read1200.sh ROW CLIP.mp4 LABEL` (banner numbers, temporal crops, sheets, the legs against main
  and against job 226's clip, the difference video, first.py, method.py; all through fasth3-cpu; ends with
  `read/ROW.done`), `tcrop1200.py`, `sheet1200.py`, `page1200.py` (index.html; rerun with every row:
  `python -I page1200.py "lm=s3hf-ex4s-10-f8-lm-s44.mp4=<label>" "f1=s3hf-ex4s-10-f8-f1-s44.mp4=<label>" ...`).
- The reference: my waiting wrappers `ref1200` and `ref1200b` were stopped (`ttp detach --stop`, my own jobs) and
  `ref1200c` started (pid 3037436, log and rc `tt-project/state/runs/4492/ref1200c.{log,rc}`): `refgo1200.sh` runs
  the like-main read first, then `refrun1200.sh` with `BLOCK_PAT=/t1188/` (the spec's gate: only task 1188's
  reference blocks the start; before, any reference venv process did). **The reference started 05:52 PST**
  (448x256, 22 frames, seed 44, 4 threads); output `/home/smarton/fasth3/data/t1200/ref/ex4-s44-f22/`, done marker
  `DONE`. It holds the task's one fasth3-cpu place until it ends: the flip clips' exports queue behind it.
- Result folder now: RULE.txt, TABLE.txt (rows main, all-off, like-main; flips 'waiting'), index.html, the like-main
  clip, `read/lm-*`, `tcrop/`, `diff/`.
- One `ttp notify` (normal) sent at about 05:55 PST: code with no switch ruled out. Obligation o425 progress about 05:55 PST.
- Chain a is at flip f1 ("gates passed: jobs so far 2, box time used 733 s"), its submit refused by the hold.
  After the flips it runs the second seed (e42 main, d42 ours all-off), then chain b runs the twins.

Caps used (05:58 PST): blx04 jobs 2 of 10 (417 and 422, 733 s = 12.2 box-minutes of 90), flips 0 of 3,
first-forward compares 0 of 2 (none needed: the like-main clip is main's), notifies 1 of 3.
/home free: 350 G at 05:55 PST.

Next model run (a flip with a mid, or all three flips posted, or a chain ended):
1. For each flip clip in `hf8-cause/`: `bash tt-project/t1200/read1200.sh fN /home/smarton/fasth3/private/sulphur3/hf8-cause/s3hf-ex4s-10-f8-fN-s44.mp4 "<label>"`
   (detached, one at a time: fasth3-cpu), check its record counts (noise, prompt, grid, dense, only the one switch
   differs from job 422's line), look at the crops at 117-124, give the verdict by RULE.txt.
2. A flip that 'changes' names the setting: `ttp notify` at once (2 left), TABLE.txt row, PROPOSAL.txt.
   None changes alone: the cause is a combination or the VAE decoder fidelity alone is not it either (f3 has it);
   say so; with flips left in the cap (3 used) the conclusion is then 'not named within the caps' for the single
   setting, with the four-setting set named.
3. When chain b ends: `authors-vs-device.txt` and the ranking by RULE.txt; second seed rows; CONCLUSION.txt;
   page1200.py with all rows; delete the weight leaf after the last render that needs it (log here); o425 receipt.

## Run 4510 (06:47 to 06:55 PST 12-03)

- The message id 2779 hold ended 06:46 PST; chain a submitted flip f1 by itself as **blx04 job 435** (06:46 PST,
  third in line behind jobs 433 and 434). Nothing was cancelled.
- **The authors' code on CPU ended 06:42 PST** (ref1200c rc 0): Sulphur 3's folder copy
  (`/home/smarton/models/sulphur-3/h3-layout`, refrun1200.sh line 21 and 56; record.json does not hold the base path)
  with HyperFlow v1.0, 448x256, 22 frames, seed 44, fp32, 8 forwards, per-forward states `forwardNN-{x,v,xa,va}.npy`,
  start noise `noise-{condition,video,audio}.npy` (sha256 8372250efb7dcfdb, b9dd9b2fe5fd9573, 68fdac8e1afc6f19),
  final latents sha256 bb08273ba5efa1fc, peak 186.8 GB, lowest MemAvailable 192.5 GB. Output:
  `/home/smarton/fasth3/data/t1200/ref/ex4-s44-f22/` (r1.mp4, authors-export.mp4, frames/, record.json, run.log).
  Nobody has looked at its frames yet.
- `runtw1200.sh <commit> check twm` and `... check two` now both say 'inputs ok' (the twins' noise files exist).
- New, model-free: `reads1200.sh` (detached `reads1200`, pid 1170563, log and rc
  `tt-project/state/runs/4510/reads1200.{log,rc}`): reads each clip chain a posts (f1, f2, f3, e42, d42) with
  `read1200.sh`, one at a time, and ends when chain a has ended and every posted clip is read. `read1200.sh` takes
  `MAIN1200` / `OURS1200` (the second seed's rows are read against the seed-42 main clip).
  `wait-flips.sh`: the probe of the wait (0 once f1-f3 are read, or chain a or the watcher ended or is gone).
- Sources and cards for CONCLUSION.txt: task 1186's `hf8-main/CONCLUSION.txt` lines 80-90 (Sulphur 3 card,
  HyperFlow card and code; card settings beside what ran).

Caps used (06:52 PST): blx04 jobs 3 of 10 (417, 422 done; 435 in line), 733 box seconds of 5400, flips 1 of 3
submitted, first-forward compares 0 of 2 (none needed), notifies 1 of 3 (the 05:55 PST one was relayed by the
coordinator at 06:10 PST; not resent). /home free 378 G at 06:48 PST.

Next model run (flips f1-f3 read, or a driver ended):
1. `cat tt-project/t1200/s3hfc.results | tail`; for f1-f3: `read/fN-banner.txt`, the job's record (job 226's noise
   sha256, prompt f5588a0c87f7, 9-point grid, 8 dense forwards, only the one switch differs from job 422's line),
   look at `tcrop/read/fN-*.jpg` at 117-124, verdict by RULE.txt. TABLE.txt rows, `page1200.py` with all rows.
2. A flip that 'changes' names the setting: one `ttp notify` (normal; 2 left) with only what is new: the setting,
   clip paths, and the authors'-code read if chain b has it by then; PROPOSAL.txt. None alone: say the set of four.
3. Then wait on both chains' rc (`tt-project/state/runs/4474/chain1200.rc`, `chaintw1200.rc`) and the reads watcher:
   second seed rows (read/e42-*, read/d42-*), `hf8-cause/authors-vs-device.txt`, the ranking by RULE.txt,
   CONCLUSION.txt, the leaf's delete (log here), o425 receipt.

## Run 4520 (07:03-07:20 PST 12-03): the hold is lifted, all three flips are in line

- Why it woke: the spec changed (message id 2802, 06:28 PST: the message id 2779 hold is lifted; the coordinator
  made `/home/smarton/fasth3/private/urgent-2779-rows-out` at 06:46 PST; 'Submit flips f1-f3 now').
- f1 (dynamic length back to ours) is blx04 job 435: chain a submitted it at 06:46:58 PST; first in line at 07:07 PST.
- **f2 and f3 submitted by this run at 07:08 PST**, ahead of chain a's own steps, so that they do not go behind
  rows that join the line later: f2 (attention matmul mode accurate) job 441 at place 6, f3 (matmul fidelities
  HiFi4) job 442 at place 7; each 600 s, preemptable, through `blx04-submit.sh` with `spec-s3hfc-f2.txt` and
  `spec-s3hfc-f3.txt` (the chain's own spec lines, budget 570). Input checks passed first (f2: only
  `MINIMAX_H3_AGMM_MODE=accurate` differs from like-main; f3: the three matmul fidelities hifi4 and
  `H3_VAE_DECODER_MM_FIDELITY=HiFi4`). Nothing was cancelled or moved.
- No duplicate: `s3hfc.state` now ends `f2.1 job 441`, `f3.1 job 442` (tab-separated), which chain a's `chain_job`
  adopts at its f2 and f3 steps. Both ids are also in `s3hfc.ran` already (the chain counts with `sort -u`, so its
  own append adds nothing; a job still in line counts as 600 box seconds until its runtime can be read). If chain a
  reaches a step after that job's result file exists it says 'kept' and posts the clip as usual.
- The authors' CPU clip, an AI read of three stills (frames 0, 11, 21 of 22, 448x256): the same shop scene, the
  green 'Greenfield Home & Garden' banner whole in all three. 22 frames end long before frame 112, so this clip
  cannot show the banner change itself; it serves the per-forward ranking of the twins only. Nobody watched motion.
- Still running, model-free: chain a (`tt-project/state/runs/4474/chain1200.*`), chain b
  (`.../4474/chaintw1200.*`), the reads watcher (`tt-project/state/runs/4510/reads1200.*`).

Caps used (07:10 PST): blx04 jobs 5 of 10 submitted (417, 422 done; 435, 441, 442 in line), 733 box seconds of
5400, flips 3 of 3 submitted, first-forward compares 0 of 2, notifies 1 of 3. /home free 375 G at 07:07 PST.

Next model run: as the list above (flips read by RULE.txt, TABLE.txt, page, notify with only what is new since
06:23 PST, PROPOSAL.txt; then second seed, twins' ranking, CONCLUSION.txt, the leaf's delete, o425 receipt).

## Run 4524 (07:13-07:30 PST 12-03): f1 names the setting

- **f1 (blx04 job 435, ended 07:12 PST) 'changes' by RULE.txt.** ltx-rt 51a4e808fa4c set like main with only
  `MINIMAX_H3_DYNAMIC_LENGTH=0`: banner-l mid 121, banner-r mid 120 (all-off 129 and 125); crops at frames 117-122
  show the lettering fading over a shelf of plants; the difference video's banner windows read 7.6 / 8.4 in frames
  100-160 against 1.4 / 1.5 before. Its record against job 422's: the same commit, noise, prompt, grid, pattern
  dddddddd; only `MINIMAX_H3_DYNAMIC_LENGTH` differs (1 in job 422, 0 in job 435).
- **Conclusion line so far: `a setting: MINIMAX_H3_DYNAMIC_LENGTH=0`** (the fixed-length, bucketed denoise path:
  75666 tokens padded to 76800; the dynamic path pads to 75776). 'Code with no switch' is out (job 422 is main's
  clip bit for bit). f2 and f3 can only add a second setting that is enough alone.
- What the switch is, from the code (ltx-rt 51a4e808fa4c, `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`):
  `_requested_dynamic_length` reads kwarg, then the environment, then the preset; `_PRESETS_BH[(4, 8)]` has
  `"dynamic_length": True`, so dynamic length is the Blackhole 4x8 default on ltx-rt as on main. The fixed-length
  path runs only when something sets `MINIMAX_H3_DYNAMIC_LENGTH=0` (or pins `trace_denoise`, `bucket_denoise`,
  `bucket_ladder`). Pad rows are meant to be left out of attention by ring attention's `logical_n` (comment near
  line 2092). The switch also moves matmul programs (`transformer_block_minimax_h3.py` `_mmrs_pin`, `_ff1_pins`):
  fused pin M6 K4 N8 and FF blocks M6 K3 N16 with dynamic on; no fused pin and FF blocks M8 K6 N16 with it off.
  Which of the two parts does it is not split (no job left in the cap for it).
- Who sets it: `/home/smarton/fasth3/private/sulphur3/SWITCHES.txt` shows this project's 'as served' arms (jobs
  154, 156, 192) and all-off arms (140, 142, 175, 176, 193, 226) all carry `LTX_TRACED=1 MINIMAX_H3_DYNAMIC_LENGTH=0`
  at load. Sulphur's serving worker's own environment was not read (its checkout is hands off); this request as
  served was never rendered.
- Written: TABLE.txt (f1 row and evidence), PROPOSAL.txt ('proposal, not landed'), CONCLUSION.txt (interim, marked
  not final), index.html (rows lm and f1, 8 videos). One `ttp notify` (normal) queued at 07:24 PST with only what is
  new since 06:23 PST. o425 progress recorded at 07:25 PST.
- Job status command that works here: `tt-device-mcp status -j <id>` (`ttp devq status blx04 <id>` says no runner).
- Still running, model-free: chain a, chain b, the reads watcher (no rc file at 07:25 PST). Jobs 441 (f2) and 442
  (f3) in line at 07:25 PST.

Caps used (07:25 PST): blx04 jobs 5 of 10 submitted (417, 422, 435 done; 441, 442 in line); box time 2106 s of 5400
by chain a's count (a job in line counts 600 s); flips 3 of 3; first-forward compares 0 of 2; notifies 2 of 3.
/home free 369 G at 07:25 PST.

Next model run (probe `sh tt-project/t1200/wait-flips.sh 3`):
1. f2 and f3 by RULE.txt: record against job 422's line (only the one switch group differs), `read/fN-banner.txt`,
   crops `tcrop/read/fN-*.jpg` at 117-124; fill the TABLE.txt rows; if one also 'changes', both settings are named
   and each alone is said to be enough (CONCLUSION.txt, PROPOSAL.txt).
2. Second seed (e42 main, d42 ours all off) by RULE.txt section 6; TABLE.txt lines.
3. Chain b's `hf8-cause/authors-vs-device.txt`: ranking by section 5. The 'ours' twin is the all-off set, which
   bundles the fixed-length path with accurate and hifi4: say so.
4. Final CONCLUSION.txt (conclusion line, ruled out, sources and cards with settings beside what ran, copied from
   `/home/smarton/fasth3/private/sulphur3/hf8-main/CONCLUSION.txt` lines 80-90, not checked, the AI-read sentence);
   `page1200.py` with every row (lm, f1, f2, f3, e42, d42).
5. The weight leaf's delete after the last render that needs it (ls, du, lsof; log time, path, G here); /home free
   before and after; `ttp obligation receipt o425`.
6. Follow-ups to name, not start: the fix decision (stop setting `MINIMAX_H3_DYNAMIC_LENGTH=0` for Sulphur 3 +
   HyperFlow 8 renders and serving); a job that splits padded length from the matmul programs; main with the switch.

## Run 4537 (08:05-08:30 PST 12-03): f2 and f3 read, cause named, answers from files, wait on the last two cells

Coordinator updates acted on: 07:28 PST (converge: read f2 and f3, then hand off; no new arm, no new CPU run of the
authors' code; answer a/b/c from files; a fix stays a proposal) and 07:45 PST (the wait is right; confirm serving's
value from its repo on this host; render no ErosMax clip; put the three answers first).

Verdicts by RULE.txt (sha256 0565f001f748, not rewritten):
- f2 (job 441, ended 08:01 PST, MINIMAX_H3_AGMM_MODE=accurate): 'stays'. Latents dc1caa44ca088c94, frames crc32
  ef02baeb, sound dc98375e1851da3f: job 422's and main's bit for bit. Ruled out as enough alone.
- f3 (job 442, ended 08:03 PST, QKV/FF_UP/SDPA hifi4 + VAE decoder HiFi4, dynamic length on): 'changes'. Mids 117 /
  116, lowest pcc 0.105 / 0.100. Crops at 120-121: plant on a shelf where main keeps the lettering. Like f1, the
  banner and back wall become plant shelves (not the all-off leg's flower photo); said in TABLE.txt as the one
  thing a strict reader could call 'undecided'.
- Conclusion: a setting, two of them, each alone enough: MINIMAX_H3_DYNAMIC_LENGTH=0 and the fidelity group at hifi4.
  hifi4 is the more exact arithmetic, so the banner turns on small numeric differences; main's picture is not shown
  to be the right one. Ranking against the authors' code still open.

Answers from files (in CONCLUSION.txt with file:line):
- Our tree's default (ltx-rt 51a4e808fa4c, pipeline_minimax_h3.py:549, :337): dynamic length.
- tt-metal main ef845e9eb28a: dynamic by default (:465-467) and has the fixed-length path too (:197, :200, :331-340).
- Serving's repo (/home/smarton/sulphur/ltx-server at 53b0d6c93580, read only): ltx_server/config.py:2196 sets
  MINIMAX_H3_DYNAMIC_LENGTH=0 for every H3 worker unless the box environment sets it. Names no Sulphur 3 mode.
  Fidelities only for the 10Eros-Max V1 modes (h3.py:161-167).
- Pad tokens: masked as keys by `logical_n` (attention_minimax_h3.py:812, :845, :873, :755; pipeline :4557-4558);
  computed as queries with zero rotary rows (pipeline :2092-2099) and dropped at the output gathers (:4554); the
  block-sparse path gives the rung as `logical_n` (attention :679-697), not run in these jobs.

CPU cost of an authors'-code clip that reaches frame 112 (not started): at least 7 h on 4 threads (about 28
CPU-core hours), more likely 7-24 h, above the 187 GB peak; over RULE.txt section 5's 6 h bound.

State at 08:22 PST: chain a (chain1200, run 4474) submitted e42 = blx04 job 452 at 08:06 PST, queued; d42 follows.
Chain b (chaintw1200, run 4474) runs the twins twm / two after chain a and writes hf8-cause/authors-vs-device.txt.
Reads watcher (reads1200, run 4510) reads e42 and d42. Jobs so far 417, 422, 435, 441, 442, 452 (6 of 10). /home
369 G free. The weight leaf under /home/smarton/fasth3/data/t1200/ is kept: d42 and the 'two' twin still need it.

Written this run: TABLE.txt (f2, f3 rows and reads, f1 wording fixed), CONCLUSION.txt, PROPOSAL.txt (rewritten:
no change proposed before the ranking), index.html (rows lm, f1, f2, f3), tt-project/t1200/wait-end.sh (probe).

Next model run (when `sh tt-project/t1200/wait-end.sh` exits 0):
1. Read e42 and d42 by RULE.txt section 6 (read/e42-*.txt, read/d42-*.txt, sheets and crops in tcrop/read/): 'ours
   shows a change main lacks there too' / 'not there' / described.
2. Read authors-vs-device.txt by section 5 ('nearer' / 'same' / 'mixed'); look at the twins' stills beside the
   authors' frames before quoting a number.
3. If a chain stalled (the lint gate under 300 G free, a job that did not run): say which cell is unfinished and
   why; do not resubmit past 10 jobs or 90 box-minutes.
4. Final TABLE.txt, CONCLUSION.txt, PROPOSAL.txt, page (add rows e42, d42).
5. Delete the weight leaf after the last render that needs it: ls, du, lsof clean, literal path; log PST time, path
   and G freed here, with /home free before and after.
6. `ttp obligation receipt o425`, tp-commit, hand-off `done` with follow-ups named, not started.

## Run 4552 (09:18-09:30 PST 12-03): woken by the 08:18 PST update (room on /home); wait goes on

- Update acked: the weight leaf is KEPT. Two steps still load it: d42 (blx04 job 462, submitted 08:58 PST, queued
  at 09:22 PST) and the 'two' twin (chain b, after chain a). Delete right after the 'two' twin's result is kept.
  Leaf (63 G by du): `/home/smarton/fasth3/data/t1200/dit_cache-main-s3hf/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`
  Open tasks' scripts (t1239, t1243, t1244, t1236, t1197, t1227, t1194, t1224) do not name the leaf. But
  tt-project/t1243/prep1243.sh:14 reads `/home/smarton/fasth3/data/t1200/jit-ours`: never delete jit-ours.
- /home free: 349 G at 09:19 PST (floor 300 G).
- e42 = blx04 job 452 (tt-metal main ef845e9eb28a, seed 42) ended 08:57 PST, exit 0, read done. Its own start
  noise (seed 42; d42 must match it, checked by the driver). Read by RULE.txt section 1: banner-l pcc 0.97 at 80,
  0.75 at 121, 0.51 at 160, 0.25 at 242, mid 164; banner-r 0.86 at 121, 0.44 at 242, mid 220: not 'stays' by the
  numbers (under 0.9 from about frame 100) and not 'changes' (mids more than 24 frames from 129 / 125). Stills
  (tcrop/read/e42-sheet-banner.jpg, frames 60-200): the lettering 'Greenfield Home & Ganden' is kept in every
  sampled frame up to 200; the window drifts slowly (the view shifts, the price tag goes from '94' to '.94', the
  rabbit's ear moves in the window). So main at seed 42 is 'undecided: slow drift, lettering kept in stills'; no
  dissolve. Section 6 then gives 'described, not counted' unless d42 shows a dissolve (crops decide).
- Jobs so far: 417, 422, 435, 441, 442, 452, 462 (7 of 10); twins make 9. Box time 1694 s before d42.
- wait-end.sh deadline moved from 12:15 to 13:00 PST (the line has run about 50 min a job; three jobs are left).

Next model run (when `sh tt-project/t1200/wait-end.sh` exits 0): the list under 'Run 4537' above, unchanged;
e42's read is above, so only d42 and authors-vs-device.txt are left to read.

## Run 4578 (11:14-12:05 PST 12-03): final read, texts, page, leaf delete, hand-off

Woken when `wait-end.sh` passed (chain b ended 11:13 PST). All renders are done: 9 blx04 jobs of 10
(417 leaf, 422 lm, 435 f1, 441 f2, 442 f3, 452 e42, 462 d42, 468 twm, 475 two). No job was submitted in this run.

- Update 11:26 PST (order o479, user msg #2867), user's words (verbatim): "Confirmed for the record: your
  dynamic-length result closes that lead, no change to serving's value. And you can pass everything without my
  word!" What changed here for it: no further blx04 job from this task; PROPOSAL.txt and the follow-ups propose
  no change to serving's MINIMAX_H3_DYNAMIC_LENGTH.
- Job 475 ('two' twin, ours all-off) has broker status 'failed, exit 6', but the render is whole and kept. Log
  `/var/log/tt-device-broker/2026-12-03_182634_475.log` ends: "T1200 kept s3hf-ex4-f22-f8-two-s44: 8 forwards,
  start noise equal", "1 passed", "T1200 two: pytest rc 0 ok 0 records 1 states 8 done yes stopped",
  "T1200_PYTEST_FAIL rc=0 first error:" (empty), "T1200_EXIT=6". The log's one error-level line is an Op message ('mesh_partition of tensor dim 3 along mesh axis 0,
  which already shards dim 0') that the completed jobs of this task print too, on both trees (jobs 422, 435, 442,
  462, 468); it has no failed-test line. Cause: my guard at
  runtw1200.sh:103 (`grep -aqE '[0-9]+ (failed|error|skipped)'`) matched ltx-rt's cache line "... 0 failed".
  Not resubmitted. Fix (match pytest's summary line only) is a named follow-up.
- Forward 8 of the authors' run: cmp1200.py had the Euler step's sign wrong and left forward 8 out. New
  `cmp8_1200.py` builds the authors' state after forward 8 from forward 8's saved input and output with
  x[k+1] = x[k] - (sigma[k+1] - sigma[k]) * v[k] (forwards 1-7 worst relative error 5.68e-08; matches the
  decode's saved input to 3.30e-08 after a scale and shift per latent channel). Output:
  `/home/smarton/fasth3/private/sulphur3/hf8-cause/authors-vs-device-f8.{json,txt}`. cmp1200.py is left as it
  was (its fix is a named follow-up); its `authors-vs-device.txt` covers forwards 1-7 only.
- Section 5 reading: 'mixed'. rel main / ours after forwards 1-8: 0.00238/0.00238, 0.00292/0.00294,
  0.00355/0.00352, 0.00465/0.00475, 0.00847/0.00837, 0.01735/0.01581, 0.03259/0.02839, 0.05265/0.04349. Ours
  lower at 5 of 8 (3, 5, 6, 7, 8), 0.826 times main's after forward 8. Sound tokens: main nearer at all 8.
- `twsheet1200.py`: stills sheet of the three legs at frames 0, 7, 14, 21
  (`.../hf8-cause/tcrop/read/tw-sheet-authors.jpg`); its yuv range was fixed to BT.601 limited. An AI looked: same
  scene and lettering in all three, no banner change in this short clip.
- Seed 42 (jobs 452, 462): section 6 reads 'anything else: described, not counted'. Both legs keep the
  'Greenfield Home & Ganden' lettering to the end, with a slow drift; mids main 164 / 220, ours 149 / 197;
  frame-difference banner windows 2.3 to 3.2 (x8) against 7.6 to 8.6 in seed 44's flips.
- Final files (11:50 PST): TABLE.txt, CONCLUSION.txt, PROPOSAL.txt, index.html in
  `/home/smarton/fasth3/private/sulphur3/hf8-cause/`. RULE.txt unchanged (sha256 0565f001f748...).
  Conclusion: 'a setting', two of them, each alone enough: MINIMAX_H3_DYNAMIC_LENGTH=0 (job 435) and the matmul
  fidelity group at hifi4 (job 442). Ruled out: code with no switch (job 422 bit-equal to main's job 334) and
  matmul mode accurate alone (job 441 bit-equal to job 422).
- page1200.py: the intro now says rows e42 and d42 have their own start noise; the page adds the authors' sheet
  and authors-vs-device-f8.txt. Page call (from `/home/smarton/fasth3/data/t1200/tmp`, `python_env/bin/python -I`):
  page1200.py "lm=...lm-s44.mp4=..." "f1=..." "f2=..." "f3=..." "e42=s3hf-ex4s-10-f8-e-s42.mp4=..."
  "d42=s3hf-ex4s-10-f8-d42-s42.mp4=...".
- Leaf delete, 11:50 PST 12-03:
  `/home/smarton/fasth3/data/t1200/dit_cache-main-s3hf/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`
  (a directory of mine, written by job 417, 63 G by du) and my symlink to it under
  `/home/smarton/fasth3/data/t1200/dit_cache-ours-s3hf/minimax-h3/`. Before: all my detached jobs ended
  (`ttp detach --list`), `lsof +D` clean, none of t1239, t1243, t1244, t1236, t1197, t1227, t1194, t1224 names
  it. /home free 472 G before, 534 G after: 62 G freed. Kept: `data/t1200/jit-ours` (t1243/prep1243.sh:14 reads
  it), jit-main, out, ref, frames, clips, pages, .npy. The other entries of the two cache folders are links into
  other tasks' caches and were not touched.
- Third and last notify queued (only what was new). Obligation o425: receipt filed for this task's part (the other owner tasks' rows were not rechecked).

Nothing is left to run. Follow-ups are named in the hand-off, none started.
- 12:10 PST: corrected one sentence on job 475's log in CONCLUSION.txt, TABLE.txt and here (the log has one
  error-level Op line, 'mesh_partition ... already shards dim 0', that the completed jobs print too; no failed-test
  line); page rebuilt. Runner guard fixed (runtw1200.sh now reads pytest's summary line only, commit
  cf2e1459fffb; line 103 in the texts is the line as of commit 96923913561c). cmp1200.py's header points to
  cmp8_1200.py (commit 6a97dc889321). result.json written in run 4578: the task is finished.
