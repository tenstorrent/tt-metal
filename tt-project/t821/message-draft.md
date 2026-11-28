**Sol attention on LightX2V (2 dense + 2 sparse steps of 4): verdict (rows complete 21:45 PST 11-27; sent 23:10 PST)**

**It passes at 6 s and at 10 s.** The last two rows, motion smoothness at 10 s, came in at 21:43 PST and are level with dense on 5 seeds: text 0.9922 dense / 0.9920 Sol, image 0.9932 / 0.9932. With them all 8 VBench rows at 10 s are inside the dense seed spread, as the 8 rows at 6 s already were; the full-size look on 5 seeds shows no seams or artifacts at either length, and the audio after sulphur's export is level with dense.

**What is not done: Sol is not on by default for LightX2V yet.** The coordinator moved that to its own task (#941, queued at 20:35 PST), which lands it as you ordered in #1320: one commit per clip length (6 s, then 10 s), each through its device check and the independent review. This task hands the switch itself to the review (branch head 68f6f0cb4f2). Until #941 lands, `H3_SOL_ATTN=1` on a LightX2V worker gives the gain at both lengths.

Sheet with clips side by side: /home/smarton/fasth3/private/sol-lightx2v-sheet/index.html

**Times, dense → Sol (1344x768, blx04, means of 5 clips per cell)**

| | 6 s text | 6 s image | 10 s text | 10 s image |
|---|---|---|---|---|
| To end of step 1 (s) | 1.52 → 1.53 | 2.05 → 2.04 | 2.59 → 2.60 | 3.39 → 3.39 |
| Step 2, dense in both (ms) | 1191 → 1191 | 1303 → 1303 | 2232 → 2239 | 2594 → 2603 |
| Steps 3 and 4, each (ms) | 1192 → 839 (1.42x) | 1302 → 1057 (1.23x) | 2234 → 1579 (1.41x) | 2596 → 1894 (1.37x) |
| Steps 2-4 together (s) | 3.58 → 2.87 | 3.91 → 3.42 | 6.70 → 5.40 | 7.79 → 6.39 |
| After denoise (s) | 1.18 → 1.10 | 0.96 → 0.93 | 2.31 → 1.90 | 2.79 → 1.44 |
| **Whole clip (s)** | **6.28 → 5.50** | **6.92 → 6.39** | **11.59 → 9.90** | **13.96 → 11.22** |

- Steps: 4 per clip. Dense runs 4 dense; Sol runs 2 dense + 2 sparse.
- Reconcile: to step 1 + steps 2-4 + after denoise = whole clip in every cell, nothing left over (10 s text with Sol: 2.60 + 5.40 + 1.90 = 9.90; 10 s image: 3.39 + 6.39 + 1.44 = 11.22).
- The gain from Sol itself is the steps 2-4 row: 0.71 s (6 s text), 0.49 s (6 s image), 1.31 s (10 s text), 1.40 s (10 s image). The 10 s dense clips also lost 0.4-1.3 s after denoise to host load while they ran (scoring was running on the box); that part is not Sol's.

**Quality**

- VBench at 6 s, dense / Sol (5 seeds; gap, and the dense seed spread): all 8 rows inside the spread.
  - Text: subject 0.9563 / 0.9558 (−0.0006, 0.0254); background 0.9607 / 0.9686 (+0.0079, 0.0112); motion 0.9927 / 0.9925 (−0.0002, 0.0007); imaging 0.6994 / 0.7002 (+0.0008, 0.0352).
  - Image: subject 0.9599 / 0.9612 (+0.0013, 0.0022); background 0.9758 / 0.9739 (−0.0019, 0.0031); motion 0.9922 / 0.9922 (0.0000, 0.0012); imaging 0.7108 / 0.7097 (−0.0011, 0.0045).
- VBench at 10 s, dense / Sol (5 seeds; gap, and the dense seed spread): all 8 rows inside the spread.
  - Text: subject 0.9257 / 0.9211 (−0.0045, 0.0320); background 0.9485 / 0.9456 (−0.0028, 0.0225); motion 0.9922 / 0.9920 (−0.0001, 0.0010); imaging 0.6714 / 0.6779 (+0.0064, 0.0250).
  - Image: subject 0.9577 / 0.9589 (+0.0012, 0.0024); background 0.9743 / 0.9734 (−0.0008, 0.0018); motion 0.9932 / 0.9932 (0.0000, 0.0004); imaging 0.7066 / 0.7048 (−0.0019, 0.0053).
- Look at full size, 20 pairs (5 seeds x text and image x 6 s and 10 s, the worst frame of each): no tile seams, grid, banding or ghosting in any Sol frame. 19 pairs look the same; one (6 s text, seed 3) is slightly softer in the background. The flaws seen at 10 s (extra ears, melted legs) are in the dense clips too.
- Audio after sulphur's export (checked 15:32 PST), loudness dense / Sol: 6 s text −16.8 / −17.6 LUFS; 6 s image −23.4 / −22.7; 10 s text −18.2 / −19.3; 10 s image −20.7 / −20.6. Gaps −1.1 to +0.7 LU, all inside the dense seed-to-seed spread (1.5 to 3.9 LU). No clipping in any clip; true peak, loudness range, noise floor and voiced share are level too (rows on the sheet).
- First pass, beside it: PSNR against dense 30.0 / 32.6 / 30.3 / 32.6 dB (6 s text, 6 s image, 10 s text, 10 s image); audio cosine 0.964 / 0.966 / 0.947 / 0.977.

**The switch branch and its review**

- The review had turned the branch away before reading it, for its size. It now sits on top of the 10Eros-Max default's branch (#929, in its own review round), so the two do not collide, and it carries three more commits that fix what four fresh code readers found: tests built on hand-written stand-ins, a pre-pass mode only tests used, and a kernel argument nothing read. The fourth reader found nothing that blocks.
- Checked on this head: 220 host tests pass and the project's checks pass. The device check of the pre-pass code these fixes touch is not in yet. My first job (blx04 job 973, 21:42-21:54 PST) ran no test: my job script had added a test file whose import this box's Python environment lacks (`No module named 'diffusers.models.transformers.transformer_minimax_h3'`), so pytest stopped before any test; nothing about the code failed. I resubmitted it at 22:58 PST with only the Sol pre-pass device tests (about 2 minutes once it runs; it waits behind two other FastH3 jobs on blx04). The review starts now and does not wait for it; the job's result goes to the coordinator when it ends (tt-project/t821/chain821d.results).
- Not re-run on this head: a whole clip. The timings and the bit-identical dense clip above are from the branch before these fixes (head 421b7614fb9). The next whole clips on this code are #929's device check and #941's device job, which includes a clip with `H3_SOL_ATTN=0`.
- This branch carries 901b3b059a6 (the 10Eros-Max preset with 3 dense steps, your #1392) and #929's 2ddd6135864 on top of it, so this review is on the path that puts that commit on ltx-rt.

**Sol in serving (#822): a second prompt length now costs nothing**

Measured on blx04 at 10 s (image job, LightX2V, Sol on), before and after the change:

| | before | after |
|---|---|---|
| Warm-up with Sol on | 2 dense steps, no sparse step warmed | 1 dense + 1 sparse step |
| First request after warm-up | 20.1 s; step 3 took 4.66 s (compiling) | 16.4 s; steps normal |
| First request at a new prompt length | 16.6 s (5.13 s to step 1, step 3 4.86 s, 2 programs compiled) | 11.7 s (3.38 s to step 1, steps normal, nothing compiled) |
| Going back to an earlier prompt length | 5.13-5.16 s to step 1 | 3.40-3.42 s to step 1 |
| Repeat at the same length | 3.25-3.36 s to step 1 | 3.28-3.41 s to step 1 |

- Sol's own output is unchanged by this (same clip checksums before and after).
- On a 4x8 box the denoise runs without traces (in our runs and in sulphur's worker), so Sol adds no trace memory there. The traced run I queued to measure trace memory could not run: the pipeline refuses a traced denoise with these settings (blx04 job 902 stopped in 1.5 s on that check).
- The first device job reported "failed" because two checks in my test script were wrong (it expected traces that a 4x8 run never makes, and no compile at all on the very first request); its measurements are complete and are the "after" column. The script is fixed.

**For sulphur (once this branch is on ltx-rt)**

- LightX2V: `H3_SOL_ATTN=1` (2 dense steps, 2 dense blocks, sinks on, tau 1.0). Once #941's default lands no variable is needed and `H3_SOL_ATTN=0` keeps a worker dense. #941 sends sulphur the note when it lands.
- Three switches are left: `H3_SOL_ATTN` (1 on at every clip length, 0 off, unset = the model's default), `H3_SOL_TAU` and `H3_SOL_DENSE_STEPS`. `H3_SOL_PRESET` is gone: the pipeline picks a model's settings from its files (the 10Eros-Max Turbo file for text jobs, the HyperFlow adapter).
- The 10Eros-Max and HyperFlow defaults are their own tasks' (#929 with its review #930, and #908); this message makes no statement about them.
- Sol only acts with `MINIMAX_H3_DYNAMIC_LENGTH=0` (fixed size rungs); with dynamic length it stays dense.

**Gap to NVIDIA's 3.7 s**

- LightX2V at 10 s with Sol: 9.90 s (text) against 3.73 s, so 6.2 s to go (dense: 11.59 s).
- Open cuts per 10 s clip, from the gap table (/home/smarton/fasth3/private/gap-table/index.html): low-res first 2 steps 1.4 s (measured on 10Eros-Max, #832); VAE decode from 1.35 s toward 0.4 s, up to 0.95 s (no cut on record gives that yet); non-attention matmuls 1.2-1.4 s at 8 steps (#769), so about 0.6-0.7 s at 4 (estimated by halving).
- All three in full would leave this model near 6.9 s, a gap of about 3.2 s. The table's best measured 4-step row is 10Eros-Max with all 4 steps sparse and low-res first steps: 6.13 s.

**Still open**

- The default-on for LightX2V: task #941 (6 s commit, then 10 s; both lengths now have their verdict).
- Known and not fixed here: when Sol is switched off on a running worker (or the adapter is swapped), Sol's buffers stay allocated; a follow-up with a device test.
- With a default that covers only clips up to 6 s, a 10 s size still sets up Sol's buffers at warm-up without using them; the device memory this takes per size is not measured (follow-up).
- Not part of this task: the 4-step quality verdict for 10Eros-Max at 10 s (the first item of your #1281), #1212 (VSA sizing), #1217 (clip assembly), #1221 (mask-pass reconcile), #1254 (low-res first steps, #66705, the gap table) and the other items of #1238.
