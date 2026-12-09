# Task 1581: spike S3, Flash 10 s first + last, Sol-Attn as NVIDIA ships it (tau 1.25)

No landing, no default change, nothing pushed to ltx-rt (`no_push`). At most 2 device jobs (one retry).

## Step 1 (done): NVIDIA's shipped Sol setting for HyperFlow Flash
Source: https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/HyperFlow-Flash
(README.md, VALIDATION.md, infer.py, sol_hyperflow_flash/{config,attention,sampler,runtime}.py).
- `config.py`: tau 1.25, dense_steps 2, edge_blocks (0, 1, 48, 49); threshold type "diag" (mean + tau * std).
- `attention.py`: a call is dense when step < dense_steps or the block is an edge block.
- `runtime.py`: edge indices count the 50 blocks of the full model; Flash t2v/fl2va drops blocks 6, 21, 22
  (47 live). In our port the 47 kept blocks are renumbered, so NVIDIA's 0, 1, 48, 49 = our 0, 1, 45, 46.
- No mask hold (mask rebuilt each sparse call), no top-k or minimum-kept floor; the +-1 block band and the
  sink rows (text, target audio, keyframe rows) are always kept; 64-token blocks; residual merge.
- 6 forwards, no CFG. Weights W8A8 INT8 with dense attention in BF16. No TeaCache, no low-res stage.
- `infer.py` offers only t2v and ref2va: NVIDIA ships no first-frame or first+last entry point for Flash.
- VALIDATION.md: GB200, 1344x768 24 FPS; t2v 10 s end to end 33.7 / 8.8 / 4.7 s on 1 / 4 / 8 GPU. No dense
  against sparse timing and no PSNR/SSIM/VBench is published; "Sol-Attn: approximate by design".

## What we run for the arm
- Tree: ltx-rt commit 2cb1d70adf6513be7f7c47df874d0a66f63bef3c (landed; 20 behind tip 14036f3c9c2f, whose
  ttnn/tt_metal differ from every build we have). Build: tt-project/worktrees/t1442-build.
- Env: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=0. The tree has no key for
  dense last blocks: the driver patches `MiniMaxH3Transformer3DModel.set_sol_request` so blocks 0, 1, 45, 46
  of 47 stay dense (first two come from dense_layers=2 of the default SolSchedule).
- Plan: wex4s-n243-f6-e-s44 (untimed), ex4s-n243-f6-e-s44, -s42, -s43. Hedgehog ex4, 243 frames, 768x1344.

## Dense reference
The spec's "job 147" is task 1488's job (tree 2cb1d70adf65, label flashon10t; calls 15.423 / 15.127 /
15.135 s for s44 / s42 / s43); its data folder is deleted. Its frames sha256 equal those of task 1510's job
135 clips, which survive losslessly: /home/smarton/fasth3/data/t1510/out/flashq256_10/ (frames/*.yuv,
*.json, results.jsonl). Those are the dense side of every row and pair.

## tau 1.0 on this same request (task 1474, QUAL-flashp1-vs-flashd1.txt)
Missed: flicker static_text 0.228/0.162, static_leaves 0.275/0.158, pulse 0.0989/0.0363, fur frame 8
1.91/2.01. Held: background ratio_own 0.947 / 1.004 / 1.030 (the tau 1.0 background miss was on text
requests). Timing then: sparse 13.77 / 13.45 / 13.47 s against dense 16.74 / 16.42 / 16.45 s.

## State (updated at each step)
- 2026-12-08 23:13 EST: nothing submitted. blx04 is paused for FastH3 (fasth3-box-health rc 1, known
  outage). Writing the rule addendum, then the scripts in this folder.
- 2026-12-08 23:25 EST: the rule addendum is fixed on disk before any clip or output folder exists:
  /home/smarton/fasth3/private/flash/RULE-add-1581.txt, sha256
  0b84022c737b3eafe79bdca147d5bafb1c98ca8295426b42498f9b28be6f70b8 (beside it as .sha256).
  In this folder: drive_flash1581.py (task 1510's driver plus T1581_DENSE_LAST: the last N blocks stay
  dense, and each clip's record gets sol_dense_blocks), run1581.sh (task 1510's job script; label
  flashsol125 = H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 T1581_DENSE_LAST=2), blx04-submit.sh
  (the template), fasth3_ab.py (copy). Nothing submitted yet.
  Next: mktree1581.sh + data folder /home/smarton/fasth3/data/t1581 (tree-2cb1d70adf65, jit copied from
  data/t1510/jit with jit.copied, cases.json from data/t1510), chain1581.sh (chain_job, at most 2 jobs),
  qual1581.sh, the check and collect modes of run1581.sh, device-lint, then
  `ttp detach chain1581 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1581/chain1581.sh`.
- 2026-12-08 23:20 EST: the pause of blx04 was lifted (coordinator update 23:17 EST); fasth3-box-health passed,
  device-lint passed (rc 0), the check and collect modes of run1581.sh passed. Data folder
  /home/smarton/fasth3/data/t1581 made by prep1581.sh (ledger entry #8431). Chain launched:
  `ttp detach chain1581 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1581/chain1581.sh 2cb1d70adf65...`;
  blx04 job 339 submitted 23:19 EST, queued behind job 338 (task 1560's, 10 min).
  The chain ends by writing /home/smarton/fasth3/data/t1581/RESULT.txt (last line `CHAIN1581 DONE`) and
  tt-project/t1581/chain1581.done (its exit code); the clips go to /home/smarton/fasth3/data/t1581/out/flashsol125.
  Next: read each record (sol_dense_blocks must say 47 blocks, dense [0, 1, 45, 46], tau 1.25; noise_sha256 equal
  to dense), the seconds table against data/t1581/out/flashq256_10 (a symlink to task 1510's dense clips), the
  `FIRST:` note, the picture rows (qual1581.sh), the pairs into /home/smarton/fasth3/private/flash/sol-tau125/.

- 23:29 EST: blx04 job 339 ended, completed exit 0, all four clips kept (chain1581.results). No second job needed for a kill.
- 23:41 EST: qual1581.sh (picture rows, bgstab on all three seeds, pairs for all seeds; smoke-tested dense vs dense, 9 min) started
  detached as `qual1581` (log `$TTP_RUN_DIR/qual1581.log`, rc file `qual1581.rc`). Table lands at
  /home/smarton/fasth3/private/flash/sol-tau125/QUAL-flashsol125-vs-flashq256_10.txt, pairs at
  /home/smarton/fasth3/private/flash/sol-tau125/pair-ex4s-n243-f6-e-s{44,42,43}.mp4.
- Flash model card (https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) read: 1344x768, 24 fps, 124-362 frames (17n+5),
  4/6/8 steps no CFG (default 6), euler, sigma grid 6: 1, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0; endpoint_timestep
  on every forward; no low-res pass, no upscaler, no TeaCache, no sparse attention on the card; tasks t2va, fl2va, ref2va;
  speed 5.2 s clip 6 steps: 8.7 s on 4x B200, 36 s on 1x H200.
- Rule note (not a rewrite): RULE-add-1581.txt says tau 1.0's background ratio "held on this request (0.947/1.004/1.030)";
  those figures are task 1474's tracking-shot row; task 1474 did not run bgstab on this request. Say so in the answer.
- Next: seconds table (fasth3_ab.py table on out/flashsol125/results.jsonl vs dense), verify sol_dense_blocks and noise sha,
  FIRST note once the background ratio is read from the table, stop rule, result.json.
