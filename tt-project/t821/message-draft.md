**Sol attention on LightX2V (2 dense + 2 sparse steps of 4): state at 20:00 PST 11-27**

**The Sol switch goes to review now (branch head 421b7614fb9). LightX2V's default-on (commit 125ca19e051) is still held for the last 2 of the 8 VBench rows at 10 s (motion smoothness, text and image).** 12 of the 20 clips those rows need were scored at 19:56 PST; the rest should be in around 22:00 PST. On the 3 seeds scored so far motion is level (text 0.9925 dense / 0.9922 Sol, image 0.9930 / 0.9930); that is a first read, not the verdict. Everything else of the verdict is in and passes: at 10 s the other 6 VBench rows are inside the dense seed spread on 5 seeds, the 6 s VBench is level with dense on all 8 rows, the full-size look on 5 seeds shows no seams or artifacts at 6 s and 10 s, and the audio after sulphur's export is level with dense.

**Your #1320 (land each piece when its check passes): the 6 s cells pass, but a 6 s-only default did not go to review as its own commit.** In today's code Sol is on or off for a whole worker, not per clip length. A change of mode on a running worker resets its warmed state (the cost of that on a 4x8 box is not measured), and warm-up runs short clips on every size, so a default keyed by clip length would warm Sol for the 10 s size too and then switch on the first real 10 s request. That needs a per-size mode and a device test with mixed lengths, which did not fit what was left of this task's budget. What goes to review now is the switch itself: once it lands, `H3_SOL_ATTN=1` on a LightX2V worker gives the gain at both lengths without waiting for the default. The default-on (LightX2V only, keyed by its LoRA file; `H3_SOL_ATTN=0` turns it off; every other model stays as it is) follows as its own commit when the two motion rows are in and not worse than dense. A follow-up task takes that; no ask to you.

Why it is late: the exabox node that was scoring the 10 s clips went to another user's job, so since 18:02 PST the scoring runs on blx04, on 3 of its 4 scoring places; a clip takes 25 to 50 minutes there.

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
- VBench at 10 s, dense / Sol (5 seeds; gap, and the dense seed spread): 6 of 8 rows in, all inside the spread; the 2 motion rows are scoring. On the 3 seeds scored so far, motion (dense / Sol): text 0.9925 / 0.9922 (−0.0002, 0.0011), image 0.9930 / 0.9930 (0.0000, 0.0001).
  - Text: subject 0.9257 / 0.9211 (−0.0045, 0.0320); background 0.9485 / 0.9456 (−0.0028, 0.0225); imaging 0.6714 / 0.6779 (+0.0064, 0.0250).
  - Image: subject 0.9577 / 0.9589 (+0.0012, 0.0024); background 0.9743 / 0.9734 (−0.0008, 0.0018); imaging 0.7066 / 0.7048 (−0.0019, 0.0053).
- Look at full size, 20 pairs (5 seeds x text and image x 6 s and 10 s, the worst frame of each): no tile seams, grid, banding or ghosting in any Sol frame. 19 pairs look the same; one (6 s text, seed 3) is slightly softer in the background. The flaws seen at 10 s (extra ears, melted legs) are in the dense clips too.
- Audio after sulphur's export (checked 15:32 PST), loudness dense / Sol: 6 s text −16.8 / −17.6 LUFS; 6 s image −23.4 / −22.7; 10 s text −18.2 / −19.3; 10 s image −20.7 / −20.6. Gaps −1.1 to +0.7 LU, all inside the dense seed-to-seed spread (1.5 to 3.9 LU). No clipping in any clip; true peak, loudness range, noise floor and voiced share are level too (rows on the sheet).
- First pass, beside it: PSNR against dense 30.0 / 32.6 / 30.3 / 32.6 dB (6 s text, 6 s image, 10 s text, 10 s image); audio cosine 0.964 / 0.966 / 0.947 / 0.977.

**Sol in serving (#822): a second prompt length now costs nothing**

Measured on blx04 at 10 s (image job, LightX2V, Sol on), before and after the change:

| | before | after |
|---|---|---|
| Warm-up with Sol on | 2 dense steps, no sparse step warmed | 1 dense + 1 sparse step |
| First request after warm-up | 20.1 s; step 3 took 4.66 s (compiling) | 16.4 s; steps normal |
| First request at a new prompt length | 16.6 s (5.13 s to step 1, step 3 4.86 s, 2 programs compiled) | 11.7 s (3.38 s to step 1, steps normal, nothing compiled) |
| Going back to an earlier prompt length | 5.13-5.16 s to step 1 | 3.40-3.42 s to step 1 |
| Repeat at the same length | 3.25-3.36 s to step 1 | 3.28-3.41 s to step 1 |

- Sol off is bit-identical: the dense clip has the same checksum before, after and in the earlier dense rows.
- Sol's own output is unchanged by this (same clip checksums before and after).
- On a 4x8 box the denoise runs without traces (in our runs and in sulphur's worker), so Sol adds no trace memory there. The traced run I queued to measure trace memory could not run: the pipeline refuses a traced denoise with these settings (blx04 job 902 stopped in 1.5 s on that check), so there is no trace memory to measure there.
- The first device job reported "failed" because two checks in my test script were wrong (it expected traces that a 4x8 run never makes, and no compile at all on the very first request); its measurements are complete and are the "after" column. The script is fixed.

**For sulphur**

- On by default today: nothing. Sol is off unless `H3_SOL_ATTN=1` is set.
- LightX2V: `H3_SOL_ATTN=1` (2 dense steps, 2 dense blocks, sinks on, tau 1.0). If the default-on lands, no variable is needed and `H3_SOL_ATTN=0` keeps a worker dense.
- 10Eros-Max v1.0: `H3_SOL_ATTN=1` plus `H3_SOL_PRESET=10eros-max` (the pipeline cannot tell this model from base H3 by itself). Settings: tau 1.13, no dense blocks, 2 dense steps, sinks on. Earlier sheet row at 10 s, 8 steps: 2.23 s to step 1 + 1.88 s (step 2, dense) + 6 x 1.38 s + 1.45 s after denoise = 13.84 s.
- HyperFlow: `H3_SOL_ATTN=1` alone (picked from the adapter). Settings: no sinks, 2 dense steps, 2 dense blocks, tau 1.0. Earlier sheet row at 10 s: 2.57 s to step 1 + 2.24 s (step 2, dense) + 6 x 1.58 s + 1.52 s after denoise = 15.82 s.
- Any explicit `H3_SOL_*` variable still overrides a preset.
- Sol only acts with `MINIMAX_H3_DYNAMIC_LENGTH=0` (fixed size rungs); with dynamic length it stays dense.
- Not final: per #1248 the 10Eros-Max and HyperFlow presets wait for #863's test of Sol on video tokens only. Their device runs on the presets are done (blx04 jobs 900 and 904, one 10 s clip each): each clip and its audio are bit-identical to the sheet's clip made with the explicit variables.

**Gap to NVIDIA's 3.7 s**

- LightX2V at 10 s with Sol: 9.90 s (text) against 3.73 s, so 6.2 s to go (dense: 11.59 s).
- Open cuts per 10 s clip, from the gap table (/home/smarton/fasth3/private/gap-table/index.html): low-res first 2 steps 1.4 s (measured on 10Eros-Max, #832); VAE decode from 1.35 s toward 0.4 s, up to 0.95 s (no cut on record gives that yet); non-attention matmuls 1.2-1.4 s at 8 steps (#769), so about 0.6-0.7 s at 4 (estimated by halving).
- All three in full would leave this model near 6.9 s, a gap of about 3.2 s. The table's best measured 4-step row is 10Eros-Max with all 4 steps sparse and low-res first steps: 6.13 s.

**Still open**

- The 2 motion rows of the 10 s VBench (about 22:00 PST), then the default-on commit and its review. A follow-up task takes both.
- Known and not fixed here: when Sol is switched off on a running worker (or the adapter is swapped), Sol's buffers stay allocated; a follow-up with a device test.
- Not part of this task: the 4-step quality verdict for 10Eros-Max at 10 s (the first item of your #1281), #1212 (VSA sizing), #1217 (clip assembly), #1221 (mask-pass reconcile), #1254 (low-res first steps, #66705, the gap table) and the other items of #1238.
