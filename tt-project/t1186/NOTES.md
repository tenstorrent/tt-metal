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

## Next steps (after the chain ends)

1. Read `s3hfe.results` and the record; quote the job log's lines on speed defaults (`load_switches`, warnings).
2. Step 3: `git log b6a097564b9a..origin/ltx-rt` on what this clip runs; re-render our leg once only if something it
   runs differs (the one job left).
3. Step 4: `banner1186.py`, temporal crops of both windows (frames 117-124, 200-207, around main's mid), the
   frame-difference video under each colour video, whole-frame sheet at 0/24/60/120/200/242, `first.py`, `dark.py`,
   `method.py`, PSNR between the legs. Open the crops and write one line.
4. Step 5: TABLE.txt, CONCLUSION.txt, the pair page in the result folder.
5. Hand-off: remove this task's weight leaf and the lossless frames (literal paths), keep clips, crops, tables.
