# Task 1092: base H3 against 10Eros-Max Turbo by forward count (file or forward count)

Deliverable folder: `/home/smarton/fasth3/private/fine-noise/file-or-forwards/` (RULE.txt, STOP-CHECK.txt, TABLE.txt,
clips/, pairs/, stills/, windows.json, measures.jsonl, bg.jsonl, fur.jsonl, psnr.jsonl). Data: `/home/smarton/fasth3/data/t1092`
(ledger #6817; the deliverable folder is #6818). Nothing here goes to ltx-rt (`no_push`).

## Done (run 3944, 12-01)

- cpu-pairs (03:05 PST): STOP-CHECK.txt. The difference between base H3 and Turbo is there on whole-frame tex_ratio
  (base 49 forwards 0.074 / 0.173 against Turbo 8-24 forwards 0.372-0.425, same start noise, coarse camera change matched).
- rule (03:10 PST, commit e66377b85852 at 03:11:36 PST, before any render): RULE.txt. Never rewritten; additions only
  below its last line, dated.
- 03:15 PST: chain launched: `ttp detach chain1092 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1092/chain1092.sh ad0eadcc6592 chain1092`
  (pid 1327549; log and rc in `tt-project/state/runs/3944/chain1092.{log,rc}`; the chain's own files here:
  `chain1092.state`, `chain1092.log`, `chain1092.results`, `chain1092.done`, `chain1092.cpu.log`).
- 03:16 PST: blx04 broker job 876 submitted (turbo-49: Turbo at 49 forwards, seeds 42 and 43; 600 s, preemptable, no rank).
  At 03:19 PST it was queued behind job 869 (sulphur, running, 25 min preemptable) and job 871 (quad).
  The chain then submits base-lo (base H3 at 24 forwards, then at 8), exports after each job (export1092.py: lossless
  qp 0 and crf 17 into file-or-forwards/clips, raw frames deleted), and at its end runs `cpu1092.sh new`
  (pairs, whole-frame measures, background of the new rows; log `chain1092.cpu.log`).
- Clips on record, fur window and PSNR (`rec1092.sh rec`, detached as rec1092 in run 3944): windows.json holds the control
  windows of task 1048 (seed 42: 330,510; seed 43: 300,492) and my own for base 49 forwards (seed 42: 330,440; seed 43:
  296,440; an AI look at frame 100, checked on frames 0 and 242: on the belly in all three). Fur window b1 flicker / amount:
  base-49f-s42 2.40 / 7.11, base-49f-s43 2.60 / 7.00 (whole frame 1.78 / 5.58 and 1.78 / 5.74). Task 1079's own window
  on seed 42 read 3.12 / 5.91: the placement moves the figure, say so. The control's seed-42 window (task 1048's) is half
  off the animal on frame 242 (stills/turbo-8f-ctl-s42-window-330-510.png): on record, not moved, said in the table.
- Picture (corrected in run 3965; the first wording here, 'the Turbo control is a close view of the hedgehog alone',
  was wrong): the Turbo control draws the whole scene (hedgehog, a green hose reel, a rabbit on a wooden table in a
  plant shop). Base H3 draws a darker hedgehog in another layout. Another picture, as RULE.txt's limits say. No
  difference in framing between Turbo at 8 and at 49 forwards is claimed.

## The wait (over: the chain ended 04:50 PST)

`bash tt-project/t1092/wait1092.sh` exits 0 once the chain has ended, whatever its outcome (1 while it runs).

## Next step as run 3944 planned it (all done in run 3965, see the end of this file)

1. `cat tt-project/t1092/chain1092.results`; for each job id: `tt-device-mcp status -j <id>` and, if a job failed, its
   last 20 log lines and first error line (`/var/log/tt-device-broker/*_<id>.log`) before naming a cause.
   Per clip: `/home/smarton/fasth3/data/t1092/out/ad0eadcc6592-<label>/results.jsonl` (forwards, seed, time on the box,
   noise_matches_control, AdaLN path, frames). A row whose noise does not match or that is not 243 frames at 1344x768
   does not count (RULE.txt).
2. Missing clips: a label gets one started job only (the task's limit of 2 jobs). A job cancelled or expired in the queue
   is no try: relaunch the same chain command (it adopts finished jobs from chain1092.state). Leave out base at 8
   forwards first if box time is short.
3. If `chain1092.cpu.log` does not end with `step bg done`: `ttp detach --step none --cores 4 cpu1092 -- bash tt-project/t1092/cpu1092.sh new`.
4. Fur windows of the six new clips: `fasth3-cpu python m1092.py stills new`, look at `stills/<key>-f100-grid.png`,
   write each window into windows.json (key `turbo-49f-s42` ...), `m1092.py boxes new`, look at the three frames, only
   then `rec1092.sh new` (fur, psnr, looks). A window is never moved after `fur` ran on its clip.
5. TABLE.txt (`export:` line; per row: attention mode, forwards, file, seed, tex_sigma, tex_fine, tex_ratio, flat_sigma,
   shimmer worst tenth, coarse change, fur window, background, PSNR, AdaLN path, noise match, clip path, box time).
6. Read RULE.txt on the rows; the word in one sentence with what it rests on and its limits; a dated note below
   RULE.txt's last line; `ttp note "result: <cell> ..."` for turbo-49, base-24, base-8 and reading, with PST times.
7. Whether whole-frame tex_ratio is what the user sees: Chili reads 0.447 / 0.433 and he sees no noise there; the
   fur window is where ours is above Chili (flicker about 1.5x, amount about 1.7x); base at 49 forwards in my windows
   reads 2.40 / 2.60 flicker against Turbo's 2.77-3.45 and Chili's 2.13 / 2.00.
8. Only if the rule reads 'the file': the list of other few-step files of this family we can load, from the official
   repositories and cards only (on disk: `/home/smarton/models/lightx2v-h3-turbo/` holds the LightX2V 4-step files
   v1.0, v1.2, v1.3 and `minimax_h3_hyperflow_8step_v1.0.safetensors`; `/home/sulphur/models/v1/` holds v1t, v1n and the
   Mystic merges v1tm, v1tm025, v1nm, v1nm025), with what the 11-30 and 12-01 rows measured for them. No new render.
9. Model-card line. Base H3 card (`/home/smarton/models/minimax-h3/README.md`): CFG-distilled weights, scheduler shift 12
   (`scheduler/scheduler_config.json`), 24 fps, shorter side 768; it gives no step count (49 is our pipeline's default,
   an assumption, as task 1079 said). 10Eros-Max card, from task 1062's audit
   (`/home/smarton/fasth3/private/fine-noise/recipe-audit/RECIPE.txt` items 11-18): 8 forwards, Euler / simple in the
   card text (lcm / simple in its workflow), shift 12 video and 3 audio, first pass at 0.4-0.6 MP in the card text
   (0.3 MP in its workflow, by task 1062's audit) with an upscale pass,
   block-sparse attention on, CRF 18 after grain. Ours here: Euler, shift 12 / 3, one pass at 1344x768, dense attention,
   crf 17, no grain; 49 forwards on Turbo and 24 / 8 on base are this task's diagnostic arms, off both cards.
10. Hand-off: result.json with `message` (the answer itself), `cells`, `no_push`; remove `/home/smarton/fasth3/data/t1092/tmp`
    scratch; `tp-commit --check` clean; kernel cache used read-only as task 1079 did (`TT_METAL_CACHE=/home/smarton/fasth3/data/t1030/jit`).

## Added 03:22 PST 12-01

- Coordinator update of 03:19 PST: a new priority-1 task (the card's two-pass recipe with the learned latent upscaler,
  message id 2109) submits blx04 jobs ahead of ours; ours add no rank and go behind it (the chain already unsets
  FH_URGENT_TASK and adds none). The two-pass recipe is that task's work: no two-pass arm is rendered here.
  So the wait can be longer than estimated; the chain needs no change.
- At 03:21 PST: job 869 (sulphur) ended, job 871 (quad) running, job 876 first in the queue.
- `rec1092` ended 0 at 03:20 PST. Fur window b1 flicker / amount (whole frame beside it):
  turbo-8f-ctl-s42 3.09 / 5.32 (1.92 / 3.76), turbo-8f-ctl-s43 2.77 / 4.69 (1.94 / 3.92),
  base-49f-s42 2.40 / 7.11 (1.78 / 5.58), base-49f-s43 2.60 / 7.00 (1.78 / 5.74).
  PSNR against the control of the seed (psnr.jsonl; for the record only): base 49 forwards 13.9 / 13.1 dB, Turbo 12-24
  forwards 16.4-18.1 dB, Turbo 8 forwards with other start noise 13.3-13.7 dB: every row is another picture than the
  control, so PSNR ranks nothing here.
- The wake's `rec1092.sh new` runs stills, boxes, fur, psnr and looks in one go: run `m1092.py stills new` first and
  write the windows before it (step 4 above).

## Done (run 3965, 12-01): the task is finished

- Chain: `chain done fail=0 jobs_ran=2 ids= 876 884 clips turbo-49=2 base-lo=4 04:50 PST` (chain1092.results).
  Job 876 (turbo-49) ended 03:59 PST, 492 s; job 884 (base-24, base-8) ended 04:44 PST, 429 s: 2 jobs of 2,
  15.4 box-minutes of 20. No further device job. All six clips: 243 frames at 1344x768, the control's start noise.
- Fur windows of the six new clips placed at 04:52 PST (AI look on stills) and written to windows.json before
  bandnoise ran on them. Their label first carried a mistyped time (05:05 PST); corrected, no coordinate changed.
- reading (05:08 PST): THE FILE, base-8 without a reading. turbo-49 0.369 / 0.442 stays high; base-24 0.144 / 0.097
  stays low; base-8 0.113 / 0.137 does not count (coarse change 0.58 / 0.89, under the rule's 1.0).
  'The file' = the weights or our loading and running of them. Dated note added below RULE.txt's last line.
- The fur window does not follow the whole-frame word cleanly: turbo-49 3.25 / 2.97, base-49 2.40 / 2.60,
  base-24 1.72 / 2.86 (all 'as Turbo's' by the side line), base-8 1.68 / 1.79 ('lower', on a near-still softer picture).
- Whole-frame tex_ratio is not by itself what the user sees (Chili reads 0.447 / 0.433, and he sees no noise there).
- TABLE.txt (a copy here; the deliverable in `/home/smarton/fasth3/private/fine-noise/file-or-forwards/`): the rows,
  the fur block, the other few-step files of the family from their cards with the rows on record (HyperFlow 0.254 /
  0.063, LightX2V v1.3 4-step 0.221 / 0.163, Mystic 0.25 on Turbo 0.433 / 0.441; task 1048 and task 1059 rows, no new
  render), the model-card lines, the limits and the pairs.
- Scratch removed (`/home/smarton/fasth3/data/t1092/tmp`, the `mktemp -d` folder). Nothing is left running.
- By the task's own line the hunt gets no further sweep without the user's word: no follow-up starts one.
