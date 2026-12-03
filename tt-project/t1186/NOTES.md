# Task 1186: Sulphur 3 + HyperFlow 8 on tt-metal main from job 226's start noise

Question: is the banner change in our Sulphur 3 + HyperFlow 8 clip (blx04 job 226) the model's own (main shows it
too) or ours? Nothing lands (`no_push`): one render on main, reads and notes.

## Rule (step 1, done before any render)

- `/home/smarton/fasth3/private/sulphur3/hf8-main/RULE.txt`, written 18:56 PST 2026-12-02, read-only, never rewritten.
- sha256 `c47d83edba639a7fafaf064b29eeb6af9a7420d357dc49ae5e5bddeefee4bb40` (also `/home/smarton/fasth3/data/t1186/RULE.sha256`).
- Calibration of the banner measure on clips already read: `/home/smarton/fasth3/data/t1186/banner-calib.json`
  (job 226: mid 129 banner-l, 125 banner-r; base H3 + HyperFlow as served: no mid; Sulphur 3 + LightX2V: cut at 111-113).

## Step 0

No clip of Sulphur 3 + HyperFlow on tt-metal main existed (task 1177 rendered Sulphur 3 + LightX2V on main only).

## Step 2: the main leg (run 4343, 19:05 PST 2026-12-02)

- Tree: `tt-project/worktrees/t1108-main` at main `ef845e9eb28a` (built, clean; nothing of ours).
  Main loads this as it is: `MiniMaxH3TurboPipeline` (`models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py`)
  takes the adapter's own grid when no step count is passed; task 1151 ran base H3 + HyperFlow on main the same way.
- Driver `drive_main1186.py` (a pytest file run from the main tree; from task 1177's driver: records the sha256 of the
  start noise, checks the transformer leaf is this task's own, writes lossless frames and the record). No patch to main.
- `runm1186.sh <sha> <seconds>`: unsets every H3/MINIMAX_H3/TT_DIT/LTX variable, sets only the model path and the
  cache folder (main's own defaults). Exit 0 = clip, 7 = out of time (the leaf job), 3 = an input is missing.
- `chain1186.sh [jobs=3]`: submits one job at a time through `blx04-submit.sh` (lint, box lock, 600 s, preemptable);
  job 1 builds the transformer leaf (about 67 G under `/home/smarton/fasth3/data/t1186/dit_cache-main-s3hf`) and ends
  at its time guard, job 2 renders. State `s3hfe.state`, results `s3hfe.results`, end marker `s3hfe.done`.
  After a clip: `post1186.py --export s3hf.e` (served export into the result folder, index row) and one notify.
- Launched as `ttp detach chain1186 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1186/chain1186.sh`.
- Job cap: 3 for this leg, 4 for the task (one left for step 3 if needed), 35 box-minutes in all.

What the result means:
- `out/s3hf.e/s3hf-ex4s-10-f8-e-s44.json` has `noise_same_as_job_226: true` and the 9-point grid with shifts 12/3 ->
  the pair is comparable; else the pair is void (RULE.txt) and the answer is undecided.

## State at 19:50 PST 2026-12-02 (run 4343)

- Chain a (`chain1186.sh`, detached, log and rc in `tt-project/state/runs/4343/chain1186.{log,rc}`): blx04 job 323
  (the leaf job on main) ended 19:42 PST at its time guard, exit 7, 563 s; main's leaf is written (535 files, empty
  marker) under `/home/smarton/fasth3/data/t1186/dit_cache-main-s3hf`. Job 334 (the render) waits in the line.
- Chain b (`chain1186b.sh`, detached, `tt-project/state/runs/4343/chain1186b.{log,rc}`): waits for `s3hfe.done`, then
  step 3's one job and the read. End marker `s3hfd2.done`, results `s3hfd2.results`, read log `s3hfd2.read.log`.

## Step 3: our leg again on today's head (decided: needed)

- Job 226's head b6a097564b9a is an ancestor of today's origin/ltx-rt b6a77fd244e6. Commits between that touch what
  this clip runs: the weekly main merge 0a817e50a13a (under it 47da4f5379dd, 5710a111f4f2, f541c76eec42);
  1544d8031e07 (kernel argument order for SFPI 7.95); 8b988449e157 (drops the LoFi and one-dense-step default tables);
  07d96d4d2f21 (VAE encoder float32 unless `H3_VAE_ENCODER_BF16=1`: the start-frame encode); 2e90730cfb74 and
  e50d1a29a6a1 (Turbo pipeline's adapter merge onto a single transformer file). Not this clip: d9c1e2311e22,
  9d86674d8c1c, 946933ca6e94, 4e1ea29b1714, b6a77fd244e6, 9f36011a7d29, e3b106246098, 89f7c2ee3aa0, debee114ed2a,
  a6a2af837d91.
- The re-render (label `s3hf.d2`, clip `s3hf-ex4s-10-f8-d2-s44`): `runo1186.sh <head> <seconds>` (from task 1140's
  run1140.sh) runs `drive_ours1186.py` (an unchanged copy of task 1140's driver) on the tree copy
  `/home/smarton/fasth3/data/t1186/tree-b6a77fd244e6` with the build in `worktrees/t1140-land` (`COMMIT.build`),
  the kernel cache copy `jit-ours`, variant d's load switches, `H3_SOL_ATTN=0`, `MINIMAX_H3_LOWRES_STEPS=0` and
  `H3_VAE_ENCODER_BF16=1` (job 226's encoder precision). The driver asserts the start noise is job 226's.
- No second weight leaf: it reads the leaf main wrote, through a link in `dit_cache-ours-s3hf/minimax-h3/`. Today's
  head takes a leaf with an empty marker as a hit (`models/tt_dit/utils/cache.py`: no content key for the
  transformer), and the driver stops on a miss instead of converting. Checked: main's leaf has the same 534 tensor
  file names and sizes as task 1165's base H3 + HyperFlow leaf, which today's head loads (digest 4e8e162e9d0726a9).
  So both legs then run main-converted weights; job 226's clip is the one that covers our own conversion, and the
  read sets the re-render against it frame by frame (`legs-today-vs-226`).
- Gates in chain b: main clip kept; under 4 jobs in the task; box time left of 35 minutes (at least 330 s); the
  leaf layout check. One more job only after a preempt, a kill or the time guard. A refusal or a failed job: job
  226's clip stays the leg and the re-render is proposed.
- Tested on CPU: `runo1186.sh <head> check` ok; `T1140_COLLECT=1` collects 1 test on today's head.

## Step 4 tooling (tested on job 226's and the base clip, `read1186.sh test`)

- `read1186.sh`: `banner1186.py`, `diff1186.py` (frame-difference videos), `tcrop1186.py`, `sheet1186.py`,
  `legs1186.py`, then first.py, dark.py, method.py; numbers under `hf8-main/read/`, pictures under `hf8-main/tcrop/`.
- Job 226's clip: banner-l mid 129 (min pcc 0.35), banner-r mid 125 (min 0.19); frame difference (x8) in the
  banner windows 1.4 before, 6.7-7.2 at frames 100-160, 1.4 after. Base H3 + HyperFlow: no mid, 0.8-1.2 throughout.

## Result (run 4385, 21:50 PST 2026-12-02): the task is finished, nothing runs

- Jobs: 323 (the leaf job on main, ended at its time guard as planned, 19:42 PST), 334 (main's clip, 20:35 PST),
  343 (our leg on today's head b6a77fd244e6, 21:30 PST). 3 of the 4 allowed. Read done 21:32 PST.
- Conclusion by RULE.txt: **ours**. Main keeps the banner (pcc against its own frame 60 at 0.999 or more in both
  windows; frame difference in the banner flat at 1.2-1.4). Our branch with every switchable change off dissolves it
  at about frames 112-128 (pcc down to 0.35 and 0.19), on job 226's head and, bit-identically, on today's head.
  Job 226 read our own weight conversion and job 343 main's, so the weights and the adapter merge are not the cause.
- "Ours" is not proof that our branch is wrong: no render with the authors' code exists for this pairing, and the
  all-off leg is not set like main (accurate against balanced attention matmuls, HiFi4 against HiFi2, bucketed
  padding to 76800 against dynamic length to 75776, plus what the branch changed without a switch).
- Files in `/home/smarton/fasth3/private/sulphur3/hf8-main/`: `RULE.txt`, `CONCLUSION.txt`, `TABLE.txt`, `index.html`
  (written by `page1186.py`; run it again after any edit of CONCLUSION.txt), the clips `s3hf-ex4s-10-f8-e-s44.mp4`
  (main) and `s3hf-ex4s-10-f8-d2-s44.mp4` (ours, today's head), `diff/`, `read/`, `tcrop/`.
- VBench of main's clip: `/home/smarton/fasth3/data/t1186/vb/s3hf-ex4s-10-f8-e-s44.log` (0.9832 / 0.9909 / 0.7894);
  ours and base H3 + HyperFlow from task 1177's logs.
- Removed at hand-off, 21:44-21:47 PST (literal paths, looked at first; all three jobs and both chains had ended):
  the 63 G weight leaf under `dit_cache-main-s3hf`, the link to it under `dit_cache-ours-s3hf`, both `.yuv` files
  (the spec's order), and this task's own copies `jit-main`, `jit-ours` and `tree-b6a77fd244e6`. The coordinator's
  update of 21:47 PST (delete the leaf and only that, log each delete) reached this run after these removals; each
  is logged in `tt-project/t1147/deleted.log`. `/home` free: 471 G before, 532 G after the leaf and the frames,
  534 G after the rest. The data folder is 40 M now (records, logs, sound, `.npy`, VBench log). Ledger entries on
  blx04: 7054 (data folder) and 7055 (result folder).
- Proposed, not started: one blx04 job with our branch set like main where a switch exists (dynamic length on,
  attention mode balanced, matmul fidelities at main's, the rest off) from the same start noise, read by the same
  rule; then flip back one at a time, or compare the first forward's output between the trees. A second seed, and a
  CPU run with the authors' code at the short size.
