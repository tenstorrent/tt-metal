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

## 23:46 EST 12-08: seconds read (job 339, one job, exit 0)

Script: `tt-project/t1581/time1581.py` (through fasth3-cpu); rows `tt-project/t1581/times1581.jsonl`;
table `/home/smarton/fasth3/private/flash/sol-tau125/SECONDS-flashsol125-vs-flashq256_10.txt`.
Start noise equal on all three seeds. Record check: 47 blocks, dense [0, 1, 45, 46], tau 1.25, dense_steps 2.

| arm | seed | call s | forwards s | forwards 3-6 each s | decode s |
|---|---|---|---|---|---|
| dense (job 135) | 44 / 42 / 43 | 15.422 / 15.127 / 15.134 | 13.302 / 13.350 / 13.373 | 2.218 / 2.224 / 2.228 | 1.304 / 1.311 / 1.297 |
| Sol tau 1.25 (job 339) | 44 / 42 / 43 | 12.916 / 12.588 / 12.626 | 10.806 / 10.855 / 10.848 | 1.594 / 1.597 / 1.596 | 1.308 / 1.290 / 1.303 |

Pairs: -2.506 / -2.539 / -2.508 s, mean -2.518 s (15.228 -> 12.710 s). Steady clips (seeds 42, 43): 15.13 -> 12.61 s.
About 0.63 s less per sparse forward (28%), four sparse forwards. Other parts within 0.05 s. fasth3-reconcile D -> P (forwards): exit 0.
Host load 60-74 in both jobs.

Earlier A/B of the same stage: task 1474, tau 1.0 on this request on the older head: -2.96 to -2.98 s a clip
(0.74 s a sparse forward when a dense forward took about 2.44 s). Tau 1.0 there = SolSchedule defaults
(tau 1.0, forwards 1-2 dense, blocks 0-1 dense, sinks, pooled). Tau 1.0's background ratio on THIS request was
never measured (the figures in RULE-add-1581.txt's history sentence are the tracking-shot row; the rule file is not rewritten).
Task 1492: tau 1.0 on the moving-camera text scene, six-seed background mean 1.143 against 1.100: MISS.

Our Sol code (tree 2cb1d70adf65): 64-token blocks, threshold q.mean(K) + tau*sqrt(q^2.var(K)), +-1 band, sinks kept,
dropped blocks folded in as their mean K/V (pooled), mask rebuilt every forward, no top-k floor.
(sol_prepass.py:57, :240-249, :374; sol_route_compute.cpp:285-303; policy.py:75-84)

## Next step
1. `qual1581` detached at 23:41 EST (about 10 min): check `tt-project/state/runs/5981/qual1581.rc`;
   table `/home/smarton/fasth3/private/flash/sol-tau125/QUAL-flashsol125-vs-flashq256_10.txt`, last line `QUAL1581 DONE`.
2. `ttp note "FIRST: ..."` with seconds and background ratio. Apply the per-seed stop rule. No second job.
3. Look at pairs (line 9). VBench only through `fasth3-score --list` (never on blx04).
4. result.json with the required lines; `ttp obligation receipt o569`.

## Final state (run 5981, 2026-12-09 about 00:00 EST): all read, stop rule MET, nothing left

- Picture rows (qual1581.sh, rc 0): `/home/smarton/fasth3/private/flash/sol-tau125/QUAL-flashsol125-vs-flashq256_10.txt`.
  Sol / dense three-seed means: flicker sign text 0.182 / 0.166 (1.10 x, MISS), leaves 0.199 / 0.164 (1.21 x, MISS),
  pulse 0.0609 / 0.0356 (MISS), fur frame 8 1.86 / 1.97 (MISS, -0.11), fur frames 24 and 120 hold, held frames 4.7 / 9.7 hold,
  eyes 1.720 / 1.768 hold, luma within 0.5 grey level, last frame 34.85 / 34.24 dB, frame 0 37.13 / 36.64 dB,
  background ratio_own 1.045 / 0.991 / 0.947, mean 0.994 (line 1.100, HOLD).
  Per seed: flicker line missed on 3 of 3, background line on 0 of 3. STOP RULE MET: no second job, no further Sol job on Flash.
- First pass: luma PSNR 30.12 dB (min 24.1), PCC latent 0.9927, PCC frames 0.9812, audio cosine 0.8171.
- VBench (vb1581.sh, wrapper around t1573/vb1573.py; 6 of 6 clips on yyz2-c31u02 through fasth3-score, rc 0), Sol / dense means:
  subject 0.9743 / 0.9745, background 0.9843 / 0.9847, imaging 0.7855 / 0.7847. Logs: `/home/smarton/fasth3/data/t1581/post/vb1581/vb/`.
- Pairs checked (1280x732, 24 fps, 243 frames, dense left, arm right, difference x8 below): `sol-tau125/pair-ex4s-n243-f6-e-s{44,42,43}.mp4`.
- Trees: the Sol arm ran on 2cb1d70adf65; the dense clips used are job 135 (tree 59c3debd2a7d), frames sha256-equal to job 147's on 2cb1d70adf65.
- Hand-off: done, outcome rejected, no follow-up. Next step: none.
