# Task 1940 notes (ErosMax fast against the authors' code on CPU, Momo case, order of message id 6390)

## State at 16:35 PST 12-15 (run 7720)
- Read: task 1936's HANDOVER.md (device kit, keys, wraps for latent saves), the ComfyUI CPU rig of tasks
  1125/1342/1495 (ref1495.py recipe driver, xdec1342.py decode of device rows, job1495.sh box staging).
- Boxes: yyz2-c21u08 answers (229 G free on /mnt/raid, raw low-step file gone, leaf there); yyz2-c31u02 answers
  (load 59 at 16:30 PST: task 1895's ref-ex5-s45 render and test6367 arms, push checks; 203 G free, 445 G RAM free).
- Nothing staged yet on either box. First note sent 16:30 PST.

## Plan
1. c21u08: fetch raw v1t (`ssh yyz2-c21u08 /mnt/raid/smarton/fasth3-t1936/get1936.sh`, 11 min), stage
   `/mnt/raid/smarton/fasth3-c21u08/t1940` (driver with latent saves), one job: base seed 42 at 243 frames with saves
   (frames sha must start 3ee162098ec44705), then the 5 s twin (121 frames). Remove raw file after the last job.
2. c31u02: stage `/mnt/raid/smarton/fasth3-t1940` (ComfyUI 89f6f3d5, venv, VAE), decode the device's final latents
   (xdec1342.py), export k25, shim.py -> `em4_refvae_s42_cpu.mp4`.
3. c31u02: fast recipe in ComfyUI (ref1495.py adapted: euler, 3 small forwards on the served grid, learned upscale,
   1 full forward from sigma 0.719, the device's noise) at 5 s or 10 s -> `em4_ref_s42_cpu[_5s].mp4`.
4. Bisect or "reference as rough". 5. em4 README entries.

## Open items / housekeeping
- change ledger entries: none yet. box-claim on c31u02: none yet. o948 progress: none yet.

## State 16:40 PST 12-15 (run 7720, after compaction 5)
- Sent: first ROWS note 16:30 PST with times (latents job 17:30, ref decode row 19:00, 5 s twin 17:45, rig up 18:00, recipe rows 22:00 at 5 s / 03:00-05:00 12-16 at 10 s). A slip needs a ROWS note before it passes.
- Ledger: #10871 (yyz2-c21u08: /mnt/raid/smarton/fasth3-c21u08/t1940 + the raw file in /mnt/raid/smarton/fasth3-t1936), #10872 (blx04: /home/smarton/fasth3/data/t1940).
- Raw low-step file fetch on c21u08: detached `t1940-getraw` (started about 16:38 PST), check:
  `tt-project/harness/bin/ttp detach --check --host yyz2-c21u08 --mirror tt-project/state/runs/7720 /mnt/raid/smarton/fasth3-c21u08/t1940/detach/t1940-getraw`
  (file: /mnt/raid/smarton/fasth3-t1936/v1t.safetensors, log get.log beside it, GET_DONE).
- Served pipeline file copy for reading: /home/smarton/fasth3/data/t1940/pipe-ba296.py (tree ba296b215de6).
- Coordinator update 16:34 PST: route blx04 -> Beanfield boxes may flap (no retry loops); when the comparison no longer
  needs them remove task 1936's files on c21u08 with mine (job folder t1936 in the lane folder, leaf
  cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln with its staging folder if 1936's, /mnt/raid/smarton/fasth3-t1936;
  ledger 10859, 10854), after the check of message id 5106 (find -xdev, only own files, no symlink/mount to elsewhere, no process uses it);
  close both entries with the listing; say /mnt/raid free in the hand-off. Never the lane's shared tree, build, venv, models.
- Driver design (not written yet): tt-project/t1940/box/drive1940.py = copy of t1936/box/drive_flash1936.py with
  T1940_FRAMES (243 / 121) and, behind T1940_SAVE=1, a recorder wrap (host tensors of args and returns to ROOT/lat/*.npy + index json) on
  pipeline._decode_video, _learned_upscale, _refine_noise, _denoise_lowres, _denoise_refine and pme.draw_request_latents,
  pme.lowres_noise_rows, pme.lowres_handoff_rows. Frames sha of base seed 42 must stay 3ee162098ec44705.
  Job script: copy of t1936/job1936c.sh -> t1940/job1940c.sh (Q=$T/t1940); stage script copy of stage1936c.sh.
- Next: write driver + job + stage, stage, send job 1 (10 s with saves), then 5 s twin; beside it stage the ComfyUI decode rig on c31u02.

## State 16:45 PST 12-15 (run 7720)

- Device chain running: `ttp detach t1940-c21` (log `tt-project/state/runs/7720/t1940-c21.log`, rc `.../t1940-c21.rc`;
  check `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7720/t1940-c21.rc`).
  Started 16:40 PST, raw low-step file present on yyz2-c21u08 (sha256 equal). Step a: label `s42a`, env `s42.env`
  (seed 42, 243 frames, `T1940_SAVE=1`); step b: label `s42f121`, env `s42f121.env` (121 frames, the 5 s twin).
  Results land in `/home/smarton/fasth3/data/t1940/c21/out/<label>/` (clips, rows.jsonl, `lat/<arm>-s42-f<N>-j<job>-c<n>/index.json` + .npy).
  Clip of step a must have frames sha prefix `3ee162098ec44705` (task 1936's base clip of that box).
- Files: `gen1940.py` (makes `box/drive1940.py` from task 1936's driver: recorder of stage-boundary tensors behind
  `T1940_SAVE=1`, `T1940_FRAMES`), `job1940c.sh`, `stage1940c.sh` (staged: 12 files equal on the box), `chain1940.sh`.
- Not saved in job a: latents after forwards 1 and 2 of the small pass (they stay on the device under Euler).
- LightX2V 5 s twin: no kit runs on c21u08's tree (task 1912's was wired to yyz2-d30u08, not ours since order o946).
  Plan: judge 5 s from the ErosMax 5 s twin's own end window beside its 10 s rows; LightX2V 5 s only if cheap.
- yyz2-c31u02: cores 21-31 and 0,3 (1 and 2 carry the box's wekanode), nice 19. Nothing staged there yet.
  Next: stage ComfyUI 89f6f3d5 + venv + video VAE in `/mnt/raid/smarton/fasth3-t1940` (job1495.sh pattern), decode the
  `_decode_video` rows of job a with `tt-project/t1342/xdec1342.py` (fp32), export k25 on blx04, shim.py row,
  `em4_refvae_s42_cpu.mp4` + README entry.
- Order o946 (yyz2-d30u08, yyz2-d35u02 not ours): nothing of this task touches them; nothing changed for it.
- Ledger: #10871 (c21u08 folder + raw file), #10872 (blx04 data folder). Task 1936's #10859, #10854 are mine to close
  at clean-up (follow-up 23027, rule of message id 5106).

## State 17:02 PST 12-15 (run 7720, 8th compaction: hand-off `waiting`)

Done
- Job a (yyz2-c21u08, broker, 142 s): seed 42 base, 243 frames, with saves. Frames sha `3ee162098ec44705` = task 1936's base
  clip. 16 tensors (226 MB) in `/home/smarton/fasth3/data/t1940/c21/out/s42a/lat/base-s42-f243-ja1-c1/` (index.json is a
  list of call records). `16-08_denoise_refine.a.3.npy` (74592, 96) = final latents, the rows `_decode_video` took (the
  refine updates its rows in place); 2016 condition rows first, then 72 latent frames x 1008 rows (24 ch, 48x84).
  Also: small-pass output `08-…`, upscale out `09-…`, hand-off `10/11-…`, refine input `15-…`, noises `01…07`. Not saved:
  latents after each small forward.
- Job b (yyz2-c21u08, broker, 275 s): 5 s twin, label `s42f121`. The tree renders 124 frames for 121 asked (frames 17n+5,
  latents 5n+2 = 37). Clip sha `18607de662bd31ff`, latents (118 MB) in `…/c21/out/s42f121/lat/`.
  Last 28 frames (96-123), k25 clip: sweater 2.000 (whole clip 1.870), mouth 1.613 (2.101), wall 0.116 (0.094), hair 1.030.
  At 10 s: sweater 0.978 (whole 1.450), mouth 0.398 (1.203), wall 0.088 (0.073), hair 0.587.
  Read: at 5 s the last 28 frames are not a still end pose (end figure = whole-clip figure), so the window carries motion.
  Open for the next run: slide a 28-frame window over the 5 s clip (cheap, shim1940.py with SHIM_WIN=a:b) and see if any
  window is still; no LightX2V 5 s twin exists (no LightX2V kit in c21u08's tree).
- `shim1940.py` checked: gives 0.978 / 0.398 / 0.088 on the device base clip, as shim.py (regflick empties sys.argv on
  import: the copy takes its clips before the import). Rows in `/home/smarton/fasth3/data/t1940/meas/`.
- c31u02: folder `/mnt/raid/smarton/fasth3-t1940` (ledger #10873), staged by `stage1940b.sh` (7 files). Set-up: ComfyUI
  89f6f3d5 and the video VAE (sha256 ok) there at 16:59 PST, venv too by 17:00 PST. /mnt/raid 193 G free at 16:59 PST, 155 G at 17:01 PST
  (weights coming in at about 70 MB/s; audio VAE and upscaler done, low-step file and text encoder under way).
- Running on c31u02 (remote detach, `survives_reboot true`, logs in `…/fasth3-t1940/detach/`):
  - `dec-r1` (started 16:58 PST by hand; the tail decode itself began 16:59:33 PST): `chain1940b.sh dev-s42 22 0` = set-up, tail decode of the last 22 latent frames
    (73 frames; the last 28 = frames 215-242), then the full decode. CPUS 21-31,0,3, 13 threads, nice 19.
    Estimates: tail about 48 min (ends about 17:48 PST), full about 2.6 h (ends about 20:40 PST).
  - `wts-r1` (16:59 PST): `rig1940.sh setup v1t te avae up` (92.3 G, public, no token, sha256 checked, resumable).
- Watcher on blx04: `t1940-watch` (run 7720; `watch1940.sh`): pulls each finished decode, exports, measures, reports;
  restarts the chain after a host restart (next name dec-r2; `$L/STARTS`). At 17:01 PST it still waited behind blx04's
  stream guard (`ttp occupancy --wait --step test g15blx04`), so nothing was pulled yet. If it is still held when the
  tail decode is done: pull by hand (`ttp lock --cpu yyz2-c31u02 -- ttp copy -- rsync -a --partial
  yyz2-c31u02:/mnt/raid/smarton/fasth3-t1940/out-dec/dev-s42-tail22/ /home/smarton/fasth3/data/t1940/c31/out-dec/dev-s42-tail22/`)
  then `bash tt-project/t1940/post1940.sh dev-s42-tail22 refvae_s42_tail22 -28:` and add the name to `$L/PULLED`.

Next (in order)
1. Read `…/c31/exp/dev-s42-tail22/shim-k25.txt` (window = last 28 frames = 215-242; |diff| to the device clip says whether
   the reference decode takes the tree's rows as they are: a large |diff| on all regions means the latent scaling is
   wrong, not that the decode differs). ROWS note: sweater, mouth, wall beside the device 0.978 / 0.398 / 0.088; say
   "partial decode of the last 22 latent frames, not proven equal to the full decode until the full one is read".
2. Write `bean/ref1940.py` from `tt-project/t1495/ref1495.py` (euler; 3 small forwards at 896x512 on the served grid,
   shift 12/3, noise `06-…`; learned upscale; hand-off; 1 full forward from sigma 0.719 with noise `05-…`; same picture
   first and last; per-forward saves, resume; copies to blx04), add `rec` to rig1940.sh and a waiter. Length: 5 s
   (124 frames, noise of job b in `…/s42f121/lat/`) costs about 9 h at 13 threads, 10 s about 18 h. Decide with the
   sliding window on the 5 s twin; cores: decode and recipe share the same 13 (stop the full decode with
   `touch /mnt/raid/smarton/fasth3-t1940/stop` + its pid if the recipe should go first, and say so).
3. Full decode row, clip `em4_refvae_s42_cpu.mp4` to em4 with README entry. 4. Bisect. 5. Clean-up on c21u08 (before
   21:30 PST for any device job; removals under the rule of message id 5106), ledger #10871, #10859, #10854.
- The two ROWS notes and the o948 progress line of this run carry a stamp about 10 min ahead (17:12 / 17:14 PST; sent 17:01 PST).
- Wake: `bash tt-project/t1940/probe1940.sh 1797387300` (tail decode pulled and measured, watcher ended, or 18:15 PST).

## State 17:26 PST 12-15 (run 7728, after its 3rd compaction)

Decided in this run (updates of 17:20 and 17:25 PST):
- Recipe length: 10 s (243 frames). The 5 s twin has no still window: its quietest 28 frames (96:124) have motion
  sweater 3.32 / mouth 3.95 (d2 2.000 / 1.613), the 10 s end pose 215:243 has motion 1.51 / 0.66 (d2 0.978 / 0.398).
  Tool: `slide1940.py <clip> [step]`.
- Full decode of the device latents stays on yyz2-c31u02 (chain of run 7720 queues it behind the tail decode): the rig of
  task 1895 on yyz2-d26u08 is the Flash author's own code with a directory-format VAE and no ComfyUI tree, so
  `bean/xdec1940.py` cannot run from it as it is, and nothing may be installed on that box.
- Recipe runs on yyz2-c21u08 host cores after task 1895's render (pid 2093622) ends (about 18:35 PST). One copy of the
  low-step file there: `/mnt/raid/smarton/fasth3-t1936/v1t.safetensors`. Text conditioning computed once on yyz2-c31u02
  (cond-p1.pt at 896x512 keyframes, cond-p2.pt at 1344x768), carried over blx04. c21u08 disk never under 175 G free.
- Cost basis (task 1495, yyz2-d26u08, 24 threads fp32): small forward 4,503-5,060 s, full forward 20,177-21,226 s.
  3 small + 1 full is about 9.6 h: small pass done about 23:00 PST, full forward about 04:00-04:45 PST 12-16, end-pose
  decode row about 05:00-05:30 PST, full clip about 07:00 PST.
- Served low-step file v1t (`/home/sulphur/models/v1/v1t.safetensors` on blx04) carries NO `source_inference_contract`
  metadata (keys: shape_merge_*, description, format): it is a plain file, so the tree's non-PDD schedule applies.
  `sig1940.py` (prints the served sigma grids from the tree's own code) must take the non-PDD branch: not done yet.
- Extracted from the served commit ba296b215de6 into /home/smarton/fasth3/data/t1940/: comfy_h3-ba296.py, sched-ba296.py,
  policy-ba296.py, pipe-ba296.py.

Exact next step:
1. Read pipe-ba296.py `_build_schedulers` / `_refine_schedulers` non-PDD branch (lines 3118-3196), print the sigmas.
2. Write `bean/ref1940.py` from `tt-project/t1495/ref1495.py` (fl2va conditioning with the same picture first and last,
   Euler, device sigmas, device noise files, split attention on the full forward, block saves, no colour put-back).
3. `bean/rig1940.sh`: commands `cond` (c31u02) and `rec` (c21u08), settable T / CPUS / THREADS.
4. cond on c31u02 (cores 21-31,0,3; restartable 17:40-18:25 PST), stage venv + ComfyUI + VAEs + upscaler on c21u08
   (ledger entry), `scale:` note, then start the recipe detached once pid 2093622 has ended.
5. Free c31u02's disk (v1t 40 G and, after cond, the text encoder) to over 150 G; say the G in a ROWS note.

## State 17:32 PST 12-15 (run 7728, after its 4th compaction)

Run 7728 began 17:09 PST (limit 120 min: hand off by 18:55 PST at the latest).

Done since the 17:26 block:
- Served recipe pinned from tree ba296b215de6 and the device job record (`steps: 4`, LOWRES_STEPS 3, REFINE_STEPS 1,
  euler, learned upscale). The served low-step file v1t has NO PDD contract in its metadata, so the non-PDD branch runs:
  p1 video sigmas = shift_12(linspace(1,0,4)) = [1.0, 0.96, 0.857143, 0.0]; audio = shift_3 of the same base.
  p2 = linear_quadratic 1 step at denoise 0.3 (start sigma 0.719), audio by shift 3/12 (= ComfyUI MiniMaxH3SigmaShift 12/3).
  ComfyUI `simple` with 3 steps is a table look-up and not exactly these: ref1940 passes the p1 sigmas itself.
  `sig1940.py` as committed assumes a PDD contract and fails on v1t: values above replace it.
- Re-noise for the refine pass is sigma*noise + (1-sigma)*latent on both sides. Device then puts colour back
  (`keep_color`), the authors' code has no such step: say so with the rows.
- Layouts: p1 video [1,24,72,32,56], p2 video [1,24,72,48,84], audio [1,32,2,405]. Device rows (N,96) ->
  `rows.reshape(1,F,H//2,W//2,24,1,2,2).permute(0,4,1,5,2,6,3,7).reshape(1,24,F,H,W)`; audio rows (810,32) ->
  `rows.reshape(2,405,32).permute(2,0,1)[None]`.
- Device noise files (blx04 `/home/smarton/fasth3/data/t1940/c21/out/s42a/lat/base-s42-f243-ja1-c1/`):
  p1 video `06-02lowres_noise_rows.o.npy`, p1 audio `03-*o.2.npy`, p2 video `05-02draw_request_latents.o.1.npy`,
  p2 audio `07-*o.2.npy`.
- c31u02: my 40 G copy of the low-step file removed (both hard links), /mnt/raid 143 G free. The one copy left is
  `/mnt/raid/smarton/fasth3-t1936/v1t.safetensors` on c21u08.
- Notes sent: update ack, ROWS note with times and disk (recipe at 10 s on c21u08 from about 18:40 PST; end-pose row of
  the reference decode about 18:15 PST, full about 21:00 PST; recipe small-pass row 23:00 PST, end-pose 05:30 PST 12-16,
  full clip 07:30 PST), tt-buddy reply, o948 progress.

Exact next step:
1. `noise1940.py` (blx04, fasth3-cpu): device noise rows -> `p1/p2-noise-video/audio.npy`, `noise.json`, `noise-device.json`.
2. `bean/ref1940.py` from `tt-project/t1495/ref1495.py`: conditioning through `MiniMaxH3ImageToVideo` (same picture
   first and last; p1 cond = same rows with keyframes encoded at 896x512), euler, p1 sigmas explicit, p2
   linear_quadratic 1 at 0.3, split attention on the full forward, deadline pieces (exit 8 -> rerun), no colour put-back.
3. `bean/rig1940.sh`: `cond` (c31u02) and `rec` (c21u08) with settable T / CPUS / THREADS.
4. `scale:` note, cond on c31u02 (restartable), carry cond files through blx04 to c21u08; remove the 48 G text
   encoder on c31u02 after; stage venv + ComfyUI + upscaler on c21u08 (ledger entry); start the recipe detached once
   pid 2093622 (task 1895's render) has ended; watcher on blx04 pulls saves.
5. Tail decode row when `/home/smarton/fasth3/data/t1940/c31/exp/dev-s42-tail22/shim-k25.txt` exists.

## State 17:42 PST 12-15 (run 7728, after its 5th compaction)

Done since 17:32 PST:
- **Step 2, end-pose row (tail decode, done)**: the device's seed 42 final latents, last 22 latent frames, through the
  authors' VAE decode on yyz2-c31u02 (13 threads fp32, 2,093 s), exported as the device clip (k25), window 215-242:
  **sweater 0.949, mouth 0.394, wall 0.085** against the device clip's 0.978 / 0.398 / 0.088 (u00 export: 0.820 /
  0.367 / 0.087). Mean |diff| to the device clip in the end window 2.0 / 1.6 / 0.6 grey levels. So the device's VAE
  decode is not where the shimmer enters: it is in the latents. Files: `/home/smarton/fasth3/data/t1940/c31/exp/dev-s42-tail22/`
  (`refvae_s42_tail22-k25.mp4`, `shim-k25.txt`). The full decode (clip `em4_refvae_s42_cpu.mp4`) is queued by the chain
  on c31u02; the run-7720 watcher `t1940-watch` pulls and measures it.
- `noise1940.py` written and run: `/home/smarton/fasth3/data/t1940/rec/noise/` holds `p1/p2-noise-video.npy`,
  `p1/p2-noise-audio.npy`, `noise.json`, `noise-device.json` (p1 video sha b909a4ab8ec036eb, p2 e20b8cf88a54dc23).
  Mapping confirmed by the device's `index.json` (p1 = `06`, p2 = `05`, sound `03` / `07`).
- yyz2-c21u08: 566 G RAM, 32 cores x 2, /mnt/raid 186 G free, python3.10 there, the low-step file
  `/mnt/raid/smarton/fasth3-t1936/v1t.safetensors` has the public file's sha256 (204b9a5d...). Task 1895's render is
  pid 2093622 on CPUs 0,3-31 (30 threads): start the recipe only when it has ended. Recipe: CPUS=4-31, 28 threads,
  `--split-attn`, `--no-decode`.
- ref1495.py (base of ref1940.py): stages `stage_noise` (skipped when noise.json exists), `stage_text`, `stage_guides`
  (skipped when cond-p1.pt, cond-p2.pt, guides.json exist), `run_pass(tag, latent, sigmas)` (reads `cond-<tag>.pt`),
  `stage_upscale` (upscale1094 from `--up-code`), block checkpoint through `REF1495_DEADLINE` (exit 8 -> rerun).

Exact next step: write `bean/ref1940.py` (see the plan in the 17:32 block), add `cond` and `rec` to `bean/rig1940.sh`,
stage, `scale:` note, cond on c31u02, rig on c21u08 (ledger entry), recipe once pid 2093622 has ended.

## State 17:59 PST 12-15 (run 7728, after its 6th compaction)

- Update 17:41 PST taken: recipe at 10 s on host cores of yyz2-c21u08 (CPUS=4-31, 28 threads, --split-attn, --no-decode),
  both decodes of the device latents stay on yyz2-c31u02; task 1936's 39 G leaf on c21u08 (ledger 10859) is removed by
  21:30 PST under the rule of message id 5106, free space in a ROWS note; line to tt-buddy on thread 3970f5017938a2c3
  before 21:00 PST; times told: small-pass row 23:00 PST, end-pose row 05:30 PST 12-16, full clip 07:30 PST.
- Device job c DONE (broker job 218 on yyz2-c21u08, 130 s, commit 801359a1d99a): small-pass latents after forward 1 and 2,
  `/home/smarton/fasth3/data/t1940/c21/out/s42c/lat/base-s42-f243-jc1-c1/step-0{1,2}-before{1,2}-{video,audio}.npy`
  (video (111712, 96): first 32256 rows are the video rows; audio (1216, 32)); clip hash 3ee162098ec44705 = job a;
  coefficient on the start noise 0.9598 and 0.8557 (expected 0.96, 0.857). No further device job is needed for the
  per-stage bisect: the leaf can go now.
- `bean/ref1940.py` written by a subagent (805 lines, compiles, never run): stage_cond (authors' node at full size, small
  keyframes re-encoded), explicit p1 sigmas, block saves every REF1940_SAVE_EVERY s inside `<tag>-fwd-<n>-blk.pt`,
  `--cond-only`, `--no-decode` (done-latents.json, "REF1940 latents ok"). Per-forward files `<tag>-fwd-<n>.npy/.json`.
  `--cond-only` without noise.json draws seed noise: seed the device noise files first (or keep cond out folder apart).
- Picture and prompt: `/home/smarton/fasth3/data/t1912/in/home.png`, `prompt.txt`. Upscaler code: tt-project/t1094/
  upscale1094.py, h3up_model.py. Device noise in authors' layout: `/home/smarton/fasth3/data/t1940/rec/noise/`.
- c21u08 at 17:55 PST: task 1895's render pid 2093622 still runs (load 30), /mnt/raid 185 G free.
- NEXT: add `cond` and `rec` to bean/rig1940.sh; stage to c31u02 (cond) and c21u08 (rig, ledger entry); start cond on
  c31u02 detached; setup venv comfy up on c21u08; watcher that starts the recipe when pid 2093622 has ended; remove the
  leaf (rule 5106) and close ledger 10859; tt-buddy line; hand off `waiting` by 18:50 PST.

## State 18:06 PST 12-15 (run 7728, after its 7th compaction)

Done since 17:59 PST:
- `bean/rec1940.sh` (cond / rec / look) and `stage1940r.sh <box>` written; staged to yyz2-c31u02 (36 s) and to
  yyz2-c21u08 (58 s, 185 G free there; ledger #10880 for /mnt/raid/smarton/fasth3-t1940 on c21u08).
- 18:02 PST: conditioning started on yyz2-c31u02 as remote detached job `cond-r1`
  (`$T/detach/cond-r1.{log,rc}`): `rec1940.sh cond s42` (device noise) then `cond tiny` (own noise, small size).
  This is ref1940.py's first run: read `$T/detach/cond-r1.log` for a traceback first.
  Check: `ttp detach --check --host yyz2-c31u02 /mnt/raid/smarton/fasth3-t1940/detach/cond-r1`.
- Nothing runs on c21u08 yet (no set-up, no rec). Task 1895's render pid 2093622 was alive at 17:55 PST.

NEXT (in order):
1. c21u08 set-up at little CPU: `ttp detach --remote yyz2-c21u08 --dir $T/detach setup-r1 -- env CPUS=36-39 bash $T/bin/rig1940.sh setup venv comfy up`.
2. Watcher on blx04 (`watchrec1940.sh`, `ttp detach t1940-rec --step none --idle-ok ...`): cond files c31u02 -> blx04
   `/home/smarton/fasth3/data/t1940/rec/s42/` -> c21u08 `$T/rec/s42/`; start `env CPUS=4-31 THREADS=28 WAITPID=2093622
   bash $T/bin/rec1940.sh rec s42` as `rec-r<n>`; pull per-forward files; restart when dead and not done.
3. After the cond files are on blx04: remove the 48 G text encoder on c31u02 (both links), ROWS note with free space.
4. Remove task 1936's 39 G leaf on c21u08 under the rule of message id 5106, close ledger 10859, ROWS note (by 21:30 PST).
5. Line to tt-buddy on thread 3970f5017938a2c3 before 21:00 PST. o948 progress before the hand-off.

## State 18:16 PST 12-15 (run 7728, after its 8th compaction: hand-off `waiting`)
Done since 18:06 PST:
- Task 1936's 39 G leaf `comfy_pruned_v1t_40222982712_resident_adaln` on yyz2-c21u08 removed at 18:10 PST under the
  rule of message id 5106 (533 files, all smarton's, 0 symlinks, 0 mount points, no process with it open; that folder
  alone). /mnt/raid free 181 G -> 220 G. Ledger 10859 closed with the listing; ROWS note of 18:11 PST sent.
  Ledger 10881 (new): task 1936's remaining job folder `/mnt/raid/smarton/fasth3-c21u08/t1936` (12 G), goes with mine
  at the end (follow-up 23027), with 10854 (`/mnt/raid/smarton/fasth3-t1936`, holds the low-step file the recipe reads).
- Watcher `t1940-rec` (watchrec1940.sh, run 7728's detached job, log `tt-project/state/runs/7728/t1940-rec.log`) runs
  since 18:10 PST: pulls the cond files from yyz2-c31u02, removes the 48 G text encoder there once both conditionings
  are home (`rec/TE-REMOVED` holds the free space: goes in a ROWS note, must be over 150 G), pushes them to
  yyz2-c21u08, starts `rec tiny` (cores 36-39) and `rec s42` (cores 4-31, 28 threads) there and restarts them
  (tiny 2 starts, s42 8, cond 3 more), pulls the per-forward saves to `/home/smarton/fasth3/data/t1940/rec/<name>/`.
  It ends by itself when `rec/s42/done-latents.json` is home; an empty `rec/watchrec.stop` ends it earlier.
- cond-r1 on yyz2-c31u02 (s42 with the device's noise, then tiny) started 18:02:34 PST; at 18:11 PST the text encoder
  was loaded and no cond file was written yet. ref1940.py has not yet run past that point anywhere: the tiny try-out
  is its first proof of forwards, upscale and pass 2.
- Line to tt-buddy sent as reply on thread 3970f5017938a2c3 at 18:14 PST (note c51a54d621a00df1): no hold needed.
- o948 progress sent 18:15 PST (next by 20:15 PST).
Times told to the chat: decode row of the device latents (full clip) about 21:00 PST (with watcher `t1940-watch`),
small-pass row 23:00 PST, end-pose row 05:30 PST 12-16, full clip 07:30 PST. A slip goes in a ROWS note before it passes.
Next run:
1. `tail -n 20 tt-project/state/runs/7728/t1940-rec.log`; `cat /home/smarton/fasth3/data/t1940/rec/TE-REMOVED` -> ROWS
   note with yyz2-c31u02's free space. If the watcher is dead (its run's detach ended), start it again:
   `ttp detach t1940-rec --step none --idle-ok "waits on CPU runs on Beanfield boxes" -- bash tt-project/t1940/watchrec1940.sh`.
2. If cond or tiny failed: read `rec/detach-<box>/*.log`, fix ref1940.py, `stage1940r.sh <box>` for both boxes
   (the watcher restarts within its limits; remove `STARTS-tiny` / `CSTARTS` lines only for a fixed cause).
3. Full-decode row of the device latents (`c31/PULLED`, clip em4_refvae_s42_cpu.mp4), and the 15 % slow-down note
   against tt-buddy's checks if the rate fell (tail decode: 2,092.9 s for 22 latent frames at load 33).
4. After forward 1 of s42: PCC of `rec/s42/p1-fwd-0.npy` against job c's `step-01-before1-video.npy` (layout in the
   block of 17:42 PST); same for forwards 2 and 3 (`08-...a.0`), then `09` (upscale) and `16` (final).
5. Decode of the reference latents on yyz2-c31u02 (tail first), rows, em4 clips and README, o948 receipt, clean-up.
Box-hours: send.sh and the chain each booked jobs a1, b1 and c1: task 1940's device seconds on yyz2-c21u08 count twice.

### 18:17 PST 12-15: update of turn 7733.0, and the wait
- Both conditionings (s42 with the device's noise, tiny) ended on yyz2-c31u02 at 18:15:10 PST with rc 0 ("REF1940 cond
  ok"); the watcher saw cond=1 at 18:15:14 PST and pulls, removes the text encoder, pushes and starts by itself.
- Update 7733.0: start the forwards at once (the watcher does), ROWS note with the start time and the new row times
  (STILL TO SEND: start time from `rec/STARTS-s42`; estimate small pass about 22:30 PST, full forward about 04:15 PST);
  Quad holds yyz2-c21u08 19:00-19:45 PST for a tray test: our run stays on at most 28 cores (4-31) until 19:45 PST, so
  the tiny try-out (cores 36-39) must have ended by 19:00 PST or be stopped then by its pid; after 19:45 PST the run
  may be widened at a forward boundary if the rate gains (say so in a note).
- box-claim: FastH3 CPU-only entry of kind other on yyz2-c21u08 until 06:00 PST 12-16, added 18:16 PST. Release when
  the run ends: `cd /home/smarton/tt-buddy-work && tt-project/harness/bin/box-claim c21u08 FastH3 --release`.
  The FastH3 entry on yyz2-c31u02 is task 1895's: never release it.
- The wait: `bash tt-project/t1940/probe1940.sh <epoch of the latest wake> [tiny]` (restart counters, watcher ended,
  blx04 restarted, full decode home, tiny done).

### 18:55 PST 12-15: run 7736: the recipe run was killed three times for memory; fixed, forward 1 runs since 18:44 PST
- Tiny try-out (7 latent frames, 4 threads on cores 36-39) ran through 3 small forwards, the upscale and the full-size
  forward: done 18:38:26 PST, latents home (`rec/tiny/`), forward seconds [175.6, 105.4, 137.3] + [164.5]. The plumbing
  works. Its cores are free (well before Quad's 19:00 PST hold).
- `rec-s42-r1..r3` (18:28:00, 18:33:30, 18:39:16 PST): rc 137 about 90 s after each start. Cause: `--split-attn`
  (ComfyUI `attention_split`, comfy/ldm/modules/attention.py:423-444) sizes its slices from the free memory (481 G of
  566 G), so the first forward of 32,256 tokens asked for over 400 G and the kernel killed it (no OOM exception on CPU;
  memory pressure in /proc/pressure/memory). Fix: `bean/rec1940.sh` passes `--split-attn` only with `SPLIT=1`; the
  default is ComfyUI's own CPU attention (`attention_sub_quad`, at most 4096 queries a slice), as task 1495 ran its
  10 s clip (140 G peak). Staged 18:42 PST (`stage1940r.sh yyz2-c21u08`, 12 files ok).
- `rec-s42-r4`: started 18:44:33 PST by the same watcher (pid 1019360; `watchrec.stop` was set and removed inside one
  sleep), python pid 2125568, CPUS 4-31, 28 threads, nice 19. "p1 forward 1: block 1/50 at 88 s", peak 142.9 G,
  363-399 G available. `STARTS-s42` has 4 lines of 8 (kept: truncating would reuse the names r1.. on the box).
- The console line of the upscaler ("回退插值：该权重不含学习型支路（旧权重）") is the authors' code saying this weights
  file has no learned PixelShuffle branch for 1.5x, so the middle resize is bilinear on features: the authors' own
  behaviour with this file, the same file and path the device recipe ports. Not a deviation of this run.
- `pcc1940.py REF_DIR DEV_DIR [--tail N]`: device against reference per stage (after forward 1, after forward 2, small
  pass end, after the upscale, final), PCC overall, per channel and on the last N latent frames. Self-check passes
  (device rows of the small pass against the device's upscale input: 1.0). Run on blx04 as
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1940/pcc1940.py
  /home/smarton/fasth3/data/t1940/rec/s42 /home/smarton/fasth3/data/t1940/c21/out/s42c/lat/base-s42-f243-jc1-c1`.
  Caveat: the reference's "state into forward n" is ComfyUI's `x` at the model call; check on the first pair that it
  is on the same scale as the device's "before n" rows (per-channel PCC is blind to scale, rms_diff is not).
- Full decode of the device latents on yyz2-c31u02: pid 735547, running since 17:34:33 PST (at the tail's rate about
  6,850 s: ends about 19:30 PST; told for 21:00 PST). Both watchers alive (pids 1019360, 3886772).
- Disk: yyz2-c21u08 /mnt/raid 220 G free (mine 4 G + 6 G; task 1936's 12 G + 38 G, all go when the run ends);
  yyz2-c31u02 187 G free after the text encoder's removal.

## 19:05 PST 12-15: run 7736, state saved after the 3rd compaction

Done since the 18:55 PST block:
- Recipe run rec-s42-r4 on yyz2-c21u08 (python pid 2125568, cores 4-31, 28 threads, nice 19, default sliced
  attention, peak 142.9 G) since 18:44:33 PST: 89 s a block (block 8 at 711 s), about 4,450 s (74 min) a small
  forward. Forward 1 ends about 19:59 PST, the small pass about 22:30 PST. Full-size forward estimated at 3.85 to
  5.06 small forwards (4.75-6.25 h): ends about 03:25-04:55 PST; then the tail decode on yyz2-c31u02 (about 35 min)
  and the full decode (about 1 h 54 min). Told times kept: small-pass row 23:00 PST, end-pose row 05:30 PST,
  full clip 07:30 PST; 05:30 PST is tight at the slow end: the first 8 blocks of the full-size forward (about
  23:15 PST) say, and a slip goes into a ROWS note before it passes.
- ROWS note with the start time and the row times sent 18:57 PST (913 characters: keep later ones under 900, check
  with `echo -n "$N" | wc -c`). `ttp obligation progress o948` sent 18:58 PST: next by 20:58 PST.
- Quad's hold on yyz2-c21u08 19:00-19:45 PST: my run stays on 28 cores, no widening after it either (said in the note).
- Reference save points (checked on the tiny try-out): the callback runs after forward n+1 computes; `p1-x-in-<n>`
  is the state into forward n+1, `p1-x0-<n>` its denoised prediction; `p1-x-in-0` is the start noise; `p1-x0-2`
  equals `p1-latent-video`; `p2-x-in-0 = 0.71875 * noise + 0.28125 * p2-up`. After forward 1 the file to compare is
  `p1-x0-0-video.npy` (pcc1940.py derives the device's from its states).
- pcc1940.py on the device files alone: denoised 1 / denoised 2 / small-pass end std 1.1437 / 1.1071 / 1.0933;
  PCC d1-d2 0.9864, d2-end 0.9958, d1-end 0.9821; noise against state 1 0.99887 (the noise file pairs with the
  device's states).
- Full decode of the device latents on yyz2-c31u02 (pid 735547) since 17:34:33 PST; at the tail's rate 6,850 s:
  ends about 19:30 PST (told 21:00 PST). 15 % line: `decode_seconds` in xdec.json above 7,880 s.

In work at 19:05 PST (temp copies, not yet renamed over the originals):
- `watch1940.sh.new`: NAME, CLIP, DN, L1940 from the environment (defaults: the running watcher's values), a watcher
  takes only its own NAME's decodes. `post1940.sh.new`: L from L1940. Rename both over the originals (the running
  watcher pid 3886772 keeps its old copy; post1940.sh with no L1940 behaves as before).
- To write: `refdec1940.sh` (once `rec/s42/done-latents.json` is home: `p2-latent-video.npy` to rows (72576, 96) +
  json with `decode_geometry` [72, 48, 84, 0], push to yyz2-c31u02 `in/ref-s42.lat.npy` / `.json`, then run the
  watcher with NAME=ref-s42 CLIP=ref DN=refdec L1940=/home/smarton/fasth3/data/t1940/c31ref TAILS="22 0"); check
  which json keys xdec1940.py reads; test the conversion on the device rows (round trip).
- To rewrite: `probe1940.sh` (it exits 0 now on STARTS-s42 >= 2 lines; it has 4): wake on the latest wake time,
  blx04 restarted, `runs/7728/t1940-rec.rc`, STARTS-s42 above 4 lines, `rec/s42/p1-x0-0-video.npy` home, 2 unique
  lines in `c31/PULLED`.

Next wake (about 20:00-20:20 PST): the full-decode row of the device latents (POST line in
`runs/7720/t1940-watch.log`; clip `c31/exp/dev-s42/em4_refvae_s42_cpu-k25.mp4` to em4 as `em4_refvae_s42_cpu.mp4`
with a README entry); PCC of forward 1 (`pcc1940.py rec/s42 c21/out/s42c/lat/base-s42-f243-jc1-c1`); ROWS notes;
obligation progress by 20:58 PST. About 22:35 PST: forwards 2 and 3, small-pass end and upscale rows (told 23:00 PST).
About 23:15 PST: the full-size block rate. End: box-claim release on yyz2-c21u08, removal of my and task 1936's
files there (ledgers 10871, 10881, 10854) under the rule of message id 5106, ledgers 10872 and 10873 when done.
Box-hours: jobs a1, b1, c1 were booked twice (say so in the hand-off).

## 19:10 PST 12-15: run 7736 hand-off (waiting)

- The 19:05 PST "in work" items are done and committed (eeac0247de6c): `watch1940.sh` and `post1940.sh` take
  NAME / CLIP / DN / L1940 from the environment (the running device-latents watcher pid 3886772 keeps its old copy);
  `lat2rows1940.py` (self-test on the device rows: the round trip gives the same rows); `refdec1940.sh` tried with the
  tiny latents (rows made, staged to yyz2-c31u02 `in/ref-tiny.*`, sha256 checked there) and started detached as
  `t1940-refdec` (run 7736, pid 3617328; it first waits for a gap between sulphur's streams on blx04, then for
  `rec/s42/done-latents.json`, then converts, stages `in/ref-s42.*` and is the decode watcher: state
  `/home/smarton/fasth3/data/t1940/c31ref/{STARTS,PULLED,watch.stop}`, clips `c31ref/exp/ref-s42-tail22/ref_s42_tail22-*.mp4`
  and `c31ref/exp/ref-s42/em4_ref_s42_cpu-*.mp4`, rows as POST lines in `runs/7736/t1940-refdec.log`).
- `probe1940.sh <latest epoch> <stage> [starts]`: stages fwd1, small, tail, full, time; wakes too when a watcher
  ended early, the recipe run was started again (STARTS-s42 above 4 lines) or blx04 was restarted.
- Recipe run at 19:06 PST: block 11 at 977 s (88.8 s a block, the rate holds under Quad's hold); /mnt/raid on
  yyz2-c21u08 219 G free. yyz2-c31u02: full decode of the device latents still running, load 26-28.

Exact next step (wake on `probe1940.sh 1797394800 fwd1`, at the latest 20:20 PST):
1. `tail -3 tt-project/state/runs/7720/t1940-watch.log`: the POST line of `dev-s42` is the full-decode row (sweater,
   mouth, wall of k25, frames 215-242, against the device base 0.978 / 0.398 / 0.088); `decode_seconds` in the PULL
   line against 6,850 s (above 7,880 s: the 15 % note with both rates). Copy
   `c31/exp/dev-s42/em4_refvae_s42_cpu-k25.mp4` to `/home/smarton/relayer-momo/em4/em4_refvae_s42_cpu.mp4` and add its
   README entry (see the README's existing entries for the form). ROWS note under 900 characters.
2. `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1940/pcc1940.py
   /home/smarton/fasth3/data/t1940/rec/s42 /home/smarton/fasth3/data/t1940/c21/out/s42c/lat/base-s42-f243-jc1-c1`:
   the row "denoised prediction of forward 1". ROWS note. `ttp obligation progress o948` by 20:58 PST.
3. Hand off waiting on `probe1940.sh <epoch of 22:45 PST> small` (small pass ends about 22:27 PST; row told for
   23:00 PST), then `time` at 23:20 PST for the full-size block rate (confirm or move 05:30 / 07:30 PST), then `tail`
   and `full`.

## 20:15 PST 12-15: run 7745 hand-off (waiting)

Done in this run:
- Step (2) is finished. Full reference VAE decode of the device's seed 42 final latents (yyz2-c31u02, 7,542 s, 13
  threads, 10 % over my 6,850 s rate, under the 15 % line): k25 clip sweater 0.947, mouth 0.388, wall 0.086 at
  frames 215-242, against the device's own decode 0.978 / 0.398 / 0.088; |diff| to the device clip 2.0 / 1.6 / 0.6 grey
  levels (u00 export: 0.812 / 0.363 / 0.088). The end-pose-only decode had said 0.949 / 0.394 / 0.085. Read: the
  device's VAE decode is not where the shimmer enters; it is already in the latents. POST line:
  `runs/7720/t1940-watch.log`; clips `/home/smarton/fasth3/data/t1940/c31/exp/dev-s42/`.
- `/home/smarton/relayer-momo/em4/em4_refvae_s42_cpu.mp4` (the k25 clip, 6026479 bytes, sha256 8b9cc2fee157...) with
  its README entry ("refvae on yyz2-c31u02 (task 1940, CPU)", added 20:05 PST).
- Forward 1 of the recipe (4,509 s, ended 20:00:04 PST): the device's denoised prediction against the reference's
  from the same noise: PCC 0.99754 (worst channel 0.98991, last 9 latent frames 0.99777), rms difference 7.0 % of the
  reference's spread (1.141 against 1.144): `/home/smarton/fasth3/data/t1940/meas/pcc-fwd1.txt`. No stage named yet.
- Two ROWS notes (the full-decode row, the forward-1 row) and `ttp obligation progress o948` at about 20:07 PST.
- New, committed (dc7a1b3d6500, 109945e9175c): `prog1940.sh` + `pccrows1940.py`, detached as `t1940-prog2` (run 7745,
  log `runs/7745/t1940-prog2.log`; the first launch `t1940-prog` was stopped by me, rc 143, to add the result
  report). Model-free: when a stage of the recipe is home it runs `pcc1940.py`, sends the row as a ROWS note, as
  progress on o948 and as a `ttp progress report result`, once per stage (markers `meas/posted-fwd2`, `posted-small`,
  `posted-final`, rows in `meas/pcc-<stage>.txt`); with no row for 105 min it records progress with the recipe run's
  last log line; after the small row it reads the first block line of the full-size forward into
  `meas/p2-block.txt`. An empty `/home/smarton/fasth3/data/t1940/prog.stop` ends it.
- `probe1940.sh` has the stage `rate` (small rows sent and `meas/p2-block.txt` there) and wakes when `t1940-prog2`
  ends early.
- Recipe run at 20:10 PST: forward 2, block 1 at 94 s (forward 1: 88 s); load 22.7; /mnt/raid 220 G free. The log
  prints blocks 1, 8, 16, ... only. Watchers alive: t1940-rec pid 1019360, t1940-refdec pid 3617328, t1940-prog2.

Times (unchanged, told to the chat): small-pass row 23:00 PST, end-pose row 05:30 PST 12-16, full clip 07:30 PST.
Estimate: forward 2 ends about 21:15-21:20 PST, forward 3 about 22:30-22:40 PST.

Exact next step (wake on `probe1940.sh 1797403920 rate`, at the latest 22:52 PST):
1. `tail -n 12 tt-project/state/runs/7745/t1940-prog2.log`: were the fwd2 and small notes sent (note rc 0, progress
   rc 0)? If `meas/posted-small` is missing: run pcc1940.py by hand (command in the 19:10 block), read
   `python_env/bin/python -I tt-project/t1940/pccrows1940.py <file> small`, send it as a ROWS note before 23:00 PST,
   or a note that says the new time if forward 3 is not done.
2. Judge the rows in `meas/pcc-small.txt`: forward 1 was 0.9975 / 7.0 %; the device-only read of the small pass
   (denoised prediction of forward 1 against its end) was 0.9821. A fall at one stage (a forward or the upscale)
   names the candidate; none: the difference grows slowly and the final latents decide.
3. `cat /home/smarton/fasth3/data/t1940/meas/p2-block.txt`: block 1 of the full-size forward at N s. Full-size
   forward about 50 x N s (check the block count in the line); then the tail decode about 35 min and the full decode
   about 1 h 54 min on yyz2-c31u02 (t1940-refdec does both by itself). Confirm or move 05:30 / 07:30 PST in a ROWS
   note. Not there yet: one ssh read of the log (as prog1940.sh does), else the first heartbeat carries it.
4. Hand off waiting on `probe1940.sh <end-pose time minus 20 min> tail`, then `full`. Then: rows of
   `em4_ref_s42_cpu.mp4` beside the device's (POST lines in `runs/7736/t1940-refdec.log`), copy to em4 with a README
   entry, the verdict ("reference as rough" or the first stage that departs), `ttp obligation receipt o948`, and the
   end-of-task removals (the 18:16 and 19:05 blocks: ledger 10871, 10880, 10881, 10854, 10872, 10873, box-claim).

## 20:55 PST 12-15: run 7755 hand-off (waiting; woken by the 20:35 PST update)

- Update taken (data of 20:35 PST, and the copy of order o951 which is task 1942's): task 1942's timed broker jobs
  on yyz2-c21u08 (from about 21:15 PST, BROKER_BOX_QUIET=1, 3-4 jobs, up to about 10 min each) pause the recipe run
  by stop signal. Checked: `rec1940.sh look` counts processes by /proc cmdline, so a stopped run is alive; the
  watcher restarts only at two looks with alive=0 and skips an empty look (lock held, ssh down). No restart follows
  a pause. Never restart the run for a zero rate in such a window.
- State 20:42 PST: forward 2 not home yet (`rec/s42/` has p1-fwd-0 only), load 17.5 on yyz2-c21u08, t1940-prog2
  (pid 4045344), t1940-rec (pid 1019360) alive, prog2's log still empty. Quad holds the box lock 20:30-21:15 PST
  (exclusive): `ttp lock --cpu yyz2-c21u08` waits until then, so forward 2 comes home after 21:15 PST; my own read
  with a 100 s timeout ended rc 143 for that reason (not a route fault; plain `ssh ... 'date; uptime'` took 1 s).
- Times told in the ROWS note of 20:50 PST (paused minutes added, at most about 40): small-pass rows and upscale at
  the latest 23:20 PST (was 22:35 PST), full-size block rate at the latest 23:55 PST, end-pose row at the latest
  06:10 PST 12-16, full clip at the latest 08:10 PST. o948 is due 09:00 PST 12-16.
- Nothing of mine runs on yyz2-c31u02 during Quad's smoke there (20:35-21:40 PST).

Exact next step (wake on `probe1940.sh 1797405000 rate`, at the latest 23:10 PST): steps 1-4 of the 20:15 PST block,
plus: paused minutes = (forward 2 + forward 3 seconds in `rec/s42/p1-fwd-{1,2}.json`) - 2 x 4,509 s, less the 6 %
slower block rate seen at 20:10 PST (94 s against 88 s); pace outside the pauses over 15 % down: a note with the
cores. If the small rows are not out by 23:10 PST: a ROWS note with the new time before 23:20 PST.

## 23:20 PST 12-15: run 7784 hand-off (woken by the `rate` probe's latest-wake time)

State of step (3), the fast recipe in the authors' code on yyz2-c21u08 (run rec-s42-r4, pid 2125541 there):
- Small pass ended 22:35 PST with no pause: forwards took 4509.0, 4603.4 and 4711.2 s. Learned upscale done 22:37 PST (116 s).
- Full-size forward: block 1/50 at 385 s, block 3/50 at 1153 s (384 s a block): it ends about 04:00 PST 12-16.
  Then `t1940-rec` pulls the latents, `t1940-refdec` decodes on yyz2-c31u02: end pose (about 35 min), then the full clip
  (about 1 h 54 min). Estimate: end-pose row about 04:45 PST, full clip about 06:45 PST. Told in the 23:18 PST ROWS note:
  end-pose row at the latest 06:10 PST, full clip at the latest 08:10 PST 12-16.
- Quad holds yyz2-c21u08's lock exclusively (its task #16159, 23:00 to about 23:45 PST), so nothing was read on the box
  after 22:57 PST: the block rate under that hold is not known.

Rows made this run (`/home/smarton/fasth3/data/t1940/meas/pcc-small-part.txt`, device against reference, seed 42):
- state after forward 1: PCC 0.99999 (rms difference 0.33 % of the reference's spread); after forward 2: 0.99994 (1.13 %)
- denoised prediction of forward 1: 0.99754 (7.01 %, worst channel 0.98991); of forward 2: 0.99731 (7.32 %, worst 0.98704)
- small pass end (the upscale's input): 0.99479 (10.17 %), worst channel 0.9782, last 9 latent frames 0.99903
- after the learned upscale and final latents: not made yet (`p2-up-video.npy` was written 4 s after `t1940-rec`'s last
  pull and the box lock was Quad's).
No stage falls; the difference grows slowly through the small pass. No verdict yet: the reference's own end-pose row decides.

Why `t1940-prog2` sent no small-pass row: it needs `rec/s42/p2-up-video.npy` at home, and `watchrec1940.sh` pulls only
when the list of forward files changes. Sent by hand in the 23:18 PST ROWS note (small-pass end row, block rate, times).

New this run:
- `rows1940.sh`, detached as `t1940-rows` (run 7784, pid 2001459, log `tt-project/state/runs/7784/t1940-rows.log`):
  every 150 s it (a) pulls the recipe's small files while `p2-up-video.npy` is not home and the box lock is free (then
  `t1940-prog2` sends the small row with the upscale's PCC), (b) sends the POST line of the end-pose decode
  (`ref_s42_tail22`) and of the full decode (`em4_ref_s42_cpu`) from `runs/7736/t1940-refdec.log` once each as a ROWS note
  and as progress on o948 (markers `meas/posted-ref-tail`, `meas/posted-ref-full`), beside the device's rows. Numbers only,
  no verdict. Stop file: `/home/smarton/fasth3/data/t1940/rows.stop`. It leaves after both rows or 12 h.
- `probe1940.sh`: stage `rows` (passes when `meas/posted-ref-full` exists), a wake when `t1940-rows` ends early, and a
  4th argument: the epoch by which the end-pose row must be sent (else it wakes).

Wait: `bash tt-project/t1940/probe1940.sh 1797436200 rows 4 1797429000` (latest wake 07:50 PST 12-16; a wake at 05:50 PST
if the end-pose row is not sent by then, so the told 06:10 PST can be moved in a ROWS note before it passes).

Next wake, in order:
1. Woken at 05:50 PST with no end-pose row: read where it stands (`rec/s42/done-latents.json` home?, `c31ref/PULLED`,
   `runs/7736/t1940-refdec.log`, the box log through `ttp lock --cpu yyz2-c21u08`), send a ROWS note with the new times
   before 06:10 PST, hand off waiting on the same probe with a later 4th argument.
2. Woken with the full clip's rows: POST lines in `runs/7736/t1940-refdec.log` (k25 and u00, sweater / mouth / wall at
   215:243) beside the device's 0.978 / 0.398 / 0.088 and the device-latents-through-reference-decode 0.947 / 0.388 / 0.086.
   Final PCC rows: `fasth3-cpu python_env/bin/python -I tt-project/t1940/pcc1940.py $R $D` (R = data/t1940/rec/s42,
   D = data/t1940/c21/out/s42c/lat/base-s42-f243-jc1-c1).
   Verdict: "the reference is as rough" with rows, or the first stage that departs. If the reference is smooth: step (4)
   does not fit the budget left (about $13 of $70): hand off done with a `continue:` follow-up for the bisect
   (reference latents through the device decode, per-stage rows are already here).
3. Copy the k25 clip of `em4_ref_s42_cpu` to `/home/smarton/relayer-momo/em4/em4_ref_s42_cpu.mp4` with its README entry
   (code and commit, weights with sha256, box, threads, seed and noise, export, time: 4 forwards = 4509 + 4603 + 4711 s +
   the full-size one, upscale 116 s).
4. `ttp obligation receipt o948 "<evidence>"`; the end-of-task removals of the 18:16 and 19:05 PST blocks (rule of message
   id 5106), ledger entries closed, box-claim entries released, free space of /mnt/raid stated; stop watchers still alive
   by pid (t1940-rec 1019360, t1940-refdec 3617328, t1940-prog2 4045344, t1940-rows 2001459; or the stop files).
5. Say in the hand-off: the box-hours of device jobs a1, b1 and c1 were booked twice; the block titled 20:55 PST was
   written at about 20:45 PST.

## 00:02 PST 12-16: run 7794 hand-off (waiting; woken by the 23:55 PST addendum: yyz2-c31u02 restarted at 23:50 PST)

Checked, nothing lost and nothing restarted:
- yyz2-c31u02 (`uptime -s` 23:50:44 PST): no job of mine ran there at the restart (the reference decode starts only when
  `rec/s42/done-latents.json` is home). `/mnt/raid` is mounted, 178 G free. My folder `/mnt/raid/smarton/fasth3-t1940`:
  `MANIFEST.sha256` (7 files) and `MANIFEST-rec.sha256` (12 files) pass, `venv/bin/python` loads torch 2.14.1+cpu, the
  video VAE file is there (5207808496 bytes), `out-dec/dev-s42*` are there. Task 1895's render there runs again (its own).
- Project host: t1940-rec 1019360, t1940-refdec 3617328, t1940-prog2 4045344, t1940-rows 2001459 all alive.
  `meas/pcc-small.txt` now has the row after the learned upscale: PCC 0.99416 (worst channel 0.97457, last 9 latent
  frames 0.99851); sent by t1940-prog2 at 23:21 PST (`meas/posted-small`).
- yyz2-c21u08, recipe run (pid 2125568, log `detach/rec-s42-r4.log`): full-size forward `kept after block 12/50 at
  4696 s` at 23:55:38 PST, about 395 s a block with the box at load 18-20: ends about 04:05 PST, up to 04:25 PST with
  task 1942's two quiet jobs (each stops the run for at most 600 s). Told times hold (end-pose row about 04:50 PST,
  latest 06:10 PST; full clip about 06:50 PST, latest 08:10 PST).
- Disk on yyz2-c21u08: `/mnt/raid` 166 G free at 23:58 PST (220 G at 20:10 PST), under the owner's 200 G floor. Mine:
  5 G (`fasth3-t1940`) + 38 G (the low-step file in `fasth3-t1936`, ledger 10854). The lane folder `fasth3-c21u08` holds
  558 G: about 54 G more since 20:10 PST (task 1946's staging and its leaf, ledger 10923). Sent in the 00:00 PST ROWS note.

Before the end-of-task removal of `fasth3-t1936` (the low-step file): task 1946's and task 1942's jobs on that box read
`<their folder>/in/v1t.safetensors`. Look first whether that is a hard link (then my removal frees nothing while theirs
stays and breaks nothing) or a symlink into `fasth3-t1936` (then do not remove it while their jobs are open: say so in
the hand-off and leave the removal to the coordinator's clean-up after task 1942's timing job).

Wait and next steps: unchanged, the block '23:20 PST 12-15' above, steps 1-5, same probe
`bash tt-project/t1940/probe1940.sh 1797436200 rows 4 1797429000`.

## 07:58 PST 12-16: run 7938, the task's end (done)

Woken by the `rows` probe (the rows of the recipe's full clip were sent).

**Verdict.** The authors' code on CPU is as rough as our device on the Momo case, seed 42, end pose (frames
215-242, shim.py, export k25; lower is steadier):

| clip | sweater | mouth | wall |
|---|---|---|---|
| device, as served (`em4_base_s42`) | 0.978 | 0.398 | 0.088 |
| device latents through the authors' VAE decode (`em4_refvae_s42_cpu.mp4`) | 0.947 | 0.388 | 0.086 |
| the fast recipe in the authors' code on CPU fp32 (`em4_ref_s42_cpu.mp4`) | 0.919 | 0.375 | 0.090 |

Without the sharpen (u00) the reference reads 0.781 / 0.353 / 0.089. The device is 6 % above the reference on
sweater and mouth, the wall 2 % below; device seeds 42 / 43 / 44 spread 0.978 / 0.722 / 0.696 on the sweater, and
LightX2V reads 0.42 there. So the shimmer is the model with this recipe, not our device path. No stage departs:
latent PCC device against reference 0.99999 after forward 1, 0.99994 after forward 2, 0.99479 at the small pass
end, 0.99416 after the learned upscale, 0.99243 on the final latents (`data/t1940/meas/pcc-final.txt`). Step (4)
(bisect) is not needed and no device fix is proposed; the reference latents through the device decode were not run.

**Done in this run.**
- `em4_ref_s42_cpu.mp4` (sha256 73384ba5bcfa...) in `/home/smarton/relayer-momo/em4` at 07:47 PST with its
  README entry (the entry first said 08:00 PST; corrected in place to 07:47 PST).
- ROWS note with the verdict; receipt on o948 recorded.
- End-of-task removals by the rule of message id 5106 (`box/endcheck-c21.sh` read-only check, then `box/endrm.sh`,
  which re-checks each folder: on the list, a real folder, no mount point or mount inside, every entry my account's,
  no open file of anyone; listings in `box/endrm-c21.out` and `box/endrm-c31.out`):
  - yyz2-c21u08: `/mnt/raid/smarton/fasth3-t1936` (38 G), `/mnt/raid/smarton/fasth3-t1940` (3.4 G),
    `/mnt/raid/smarton/fasth3-c21u08/t1940` (6.1 G), `/mnt/raid/smarton/fasth3-c21u08/t1936` (11.6 G) removed;
    `/mnt/raid` free 222 G before, 281 G after. Ledger entries 10854, 10871, 10880, 10881 closed.
  - yyz2-c31u02: `/mnt/raid/smarton/fasth3-t1940` removed; `/mnt/raid` free 160 G before, 170 G after. Ledger
    entry 10873 closed. Task 1895's rig, render and its CPU hold there were not touched.
  - The only link to another place in either rig was `venv/bin/python3.10 -> /usr/bin/python3.10`; the link was
    unlinked, the system file not touched.
- FastH3's CPU-only hold of this task on yyz2-c21u08 released (box-claim). The holds on yyz2-c31u02 and
  yyz2-d26u08 are task 1895's and stay.
- Kept: `/home/smarton/fasth3/data/t1940` on the project host (latents, clips, rows; ledger entry 10872 ends
  12-22), and the three clips in em4.

**Nothing of this task runs anywhere now.** Left open, not started: the reference on seeds 43 and 44 (about 10 h
of CPU each) if the 6 % on seed 42 must be told from seed spread.

Bookkeeping: the box-hours of device jobs a1, b1 and c1 were booked twice; the block titled 20:55 PST above was
written at about 20:45 PST.

### 07:59 PST 12-16: mouth crops (a look by eye, no measure)

3x crops of the mouth box from the three em4 clips, in em4 as `em4_ref_s42_mouth3x_f120-121.png` and
`em4_ref_s42_mouth3x_f228-229.png` (README entry added). At the end pose (228-229) the mouth is closed: the mouth
row of frames 215-242 measures lips, not teeth. In the laugh (120-121) the teeth show in all three clips with the
same jagged lower edge, changing from one frame to the next, in the authors' code as on the device. Whole-clip
mouth row (shim.py, k25): device 1.203, the authors' code 1.296; whole-clip sweater 1.450 against 1.577.
The "3x teeth notches are the same in every arm" line of the spec is task 1936's, about device arms.
