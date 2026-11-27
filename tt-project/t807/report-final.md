**Answer.** On the v1.0 file sulphur serves, judged by VBench against dense on the same 5 seeds plus a side-by-side look of stills (PSNR, PCC and audio cosine are first-pass numbers, not a verdict). At 8 forwards, as served: quality-safe on video (VBench not lower than dense on 4 dimensions, look clean): d1, card13; not shown safe, VBench lower than dense: card10 (motion -0.00049 against dense's 0.99215, seed sd 0.00048); c@1.68 (motion -0.00053 against dense's 0.99215, seed sd 0.00048); c@1.97 (motion -0.00054 against dense's 0.99215, seed sd 0.00048); wf10 (motion -0.00083 against dense's 0.99215, seed sd 0.00048). On motion smoothness every Sol arm scores a little lower than dense: by 0.00040 (card13) to 0.00083 (wf10) on dense's 0.99215, on 4 or more of the 5 seeds for each arm. The rule's threshold, dense's own seed sd of 0.00048, falls inside that range: card13 (-0.00040) and d1 (-0.00044) are inside it and card10 (-0.00049), c@1.68 (-0.00053), c@1.97 (-0.00054) and wf10 (-0.00083) outside, so the split between d1 and card10 rests on 0.00004. The look was of stills, so it does not test motion. Subject, background and imaging are within spread for every arm. At 4 forwards: quality-safe on video (VBench not lower than dense on 3 dimensions, look clean): d1, c@1.68, c@1.97; not shown safe, VBench lower than dense: card13 (background -0.007 against dense's 0.975, seed sd 0.006); card10 (background -0.009 against dense's 0.975, seed sd 0.006); wf10 (imaging -0.012 against dense's 0.710, seed sd 0.010). The sparser c@1.68 and c@1.97 are within spread there, so that gap does not grow with sparsity; it is small, but beyond the rule fixed in advance. The user passed the card13 cell (v1.0, 6 s, seed 0) by eye; our own look was of stills, by an AI viewer, and found no artifact or seam in any arm. First-pass numbers: every Sol arm gives a different take of the clip (mean PSNR 15.5-21.0 dB, mean audio cosine 0.68-0.81 against dense's clip). Audio by its own quality: no arm clips or raises the noise floor; every Sol arm is a few LU quieter than dense (measured, not listened to), which alone is not a fail. The card's "13%" and "10%" are the share kept; our threshold needs tau 1.68 and 1.97 to keep that (arms c@1.68 and c@1.97); tau 1.13 and 1.28 (arms card13 and card10) keep 21% and 18.5%. Savings: a sparse step is 1.36x (d1) to 1.50x (10% kept) of dense, under the 1.55x bar. The 6 s clip goes from 9.85 s to 7.66-7.92 s at 8 forwards and from 5.83 s to 4.26-4.62 s at 4; the 10 s clip from 16.87 s to 13.8 s (1.22x), still 10.1 s over NVIDIA's 3.7 s. Sheet: `/home/smarton/fasth3/private/card-sparsity-sheet/index.html`.

**What the card asks for and what we ran.** The card's percent is the share kept (#803: ComfyUI `nodes_sparse_attention.py:401-446`). Our Sol code has only a threshold (tau), no fixed-share mode and no VSA cube mode, so the card arms are the nearest tau. Measured, tau 1.13 and 1.28 keep 21% and 18.5% of key blocks on v1.0, not 13% and 10% (8 points off), so I added the two taus that hit the card's numbers: tau 1.68 keeps 13.0%, tau 1.97 keeps 10.0%.

| arm | tau | dense forwards (8 fwd / 4 fwd) | dense layers | what it is |
|---|---|---|---|---|
| dense | - | all | all | Sol off, as sulphur serves |
| d1 | 1.0 | 1 / 1 | 2 | our own schedule |
| card13 | 1.13 | 2 / 1 | 0 | card "13% SLA, all blocks, start at 0.2", tau from theory |
| card10 | 1.28 | 2 / 1 | 0 | card "10% VSA, all blocks, start at 0.2", tau from theory |
| c@1.68 | 1.68 | 2 / 1 | 0 | card schedule at the tau that really keeps 13% |
| c@1.97 | 1.97 | 2 / 1 | 0 | card schedule at the tau that really keeps 10% |
| wf10 | 1.28 | 0 / 0 | 2 | sparse from the first forward, 2 dense layers |

All rows: t2v, 1344x768, blx04 Galaxy 4x8, code 57a5048bffc1 (60a701ca plus #794's Sol fix a182fbb4a6a5 and 9142aca30618, so every Sol row here, 6 s and 10 s, has the fix). PSNR, PCC and audio cosine are against the dense clip of the same seed and checkpoint. They are a first pass: they say how far an arm's clip is from dense's clip, not whether it is good, and no arm is dropped on them. The verdict is VBench not worse than dense on the same seeds plus a side-by-side look (visible artifacts or tile seams fail); audio is judged by its own quality, measured the same way for dense and for each arm. "x dense" is the speed-up of a sparse step. NVIDIA's bar for Sol (msg #999) is 1.55x a sparse step: no arm reaches it, the best is 1.50x.

**v1.0, 8 forwards, 6 s (158 frames), seeds 0-4.** Weights: `/home/sulphur/models/v1/v1t.safetensors` on blx04 (= TenStrip's public `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` by sha256).

| arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | PCC mean / min | audio cos mean / min | VBench vs dense | verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1049 | 1.00 | 9.85 | - | - | - | - | reference |
| d1 | 23.4% | 772 | 1.36 | 7.79 | 17.6 / 15.7 | 0.882 / 0.820 | 0.74 / 0.54 | subject -0.006 within spread; background +0.004 within spread; imaging -0.006 within spread; motion -0.00044 within spread | quality-safe on video: VBench not lower than dense on 4 dimensions; look clean; audio: no clipping, floor -49 dBFS (dense -48), 3.2 LU quieter than dense |
| card13 | 21.1% | 751 | 1.40 | 7.92 | 21.0 / 19.6 | 0.946 / 0.927 | 0.79 / 0.58 | subject -0.003 within spread; background +0.005 within spread; imaging -0.003 within spread; motion -0.00040 within spread | quality-safe on video: VBench not lower than dense on 4 dimensions; look clean; audio: no clipping, floor -49 dBFS (dense -48), 3.5 LU quieter than dense |
| card10 | 18.5% | 740 | 1.42 | 7.80 | 20.6 / 19.4 | 0.941 / 0.923 | 0.78 / 0.57 | subject -0.000 within spread; background +0.006 within spread; imaging -0.001 within spread; motion -0.00049 lower | not shown safe: VBench lower than dense on motion (-0.00049); look clean; audio: no clipping, floor -49 dBFS (dense -48), 3.7 LU quieter than dense |
| c@1.68 | 13.0% | 715 | 1.47 | 7.66 | 19.5 / 18.7 | 0.925 / 0.910 | 0.76 / 0.57 | subject -0.002 within spread; background +0.005 within spread; imaging +0.002 within spread; motion -0.00053 lower | not shown safe: VBench lower than dense on motion (-0.00053); look clean; audio: no clipping, floor -49 dBFS (dense -48), 3.5 LU quieter than dense |
| c@1.97 | 10.0% | 699 | 1.50 | 7.77 | 18.8 / 18.6 | 0.913 / 0.900 | 0.76 / 0.71 | subject -0.000 within spread; background -0.001 within spread; imaging +0.007 within spread; motion -0.00054 lower | not shown safe: VBench lower than dense on motion (-0.00054); look clean; audio: no clipping, floor -49 dBFS (dense -48), 2.8 LU quieter than dense |
| wf10 | 18.7% | 751 | 1.40 | 7.72 | 15.5 / 14.5 | 0.809 / 0.764 | 0.72 / 0.51 | subject +0.000 within spread; background +0.007 within spread; imaging -0.007 within spread; motion -0.00083 lower | not shown safe: VBench lower than dense on motion (-0.00083); look clean; audio: no clipping, floor -51 dBFS (dense -48), 4.8 LU quieter than dense |

**v1.0, 4 forwards, 6 s (158 frames), seeds 0-4.** Same weights file.

| arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | PCC mean / min | audio cos mean / min | VBench vs dense | verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1050 | 1.00 | 5.83 | - | - | - | - | reference |
| d1 | 23.6% | 772 | 1.36 | 4.62 | 19.9 / 18.1 | 0.927 / 0.895 | 0.81 / 0.72 | subject -0.003 within spread; background -0.003 within spread; imaging -0.002 within spread | quality-safe on video: VBench not lower than dense on 3 dimensions; look clean; audio: no clipping, floor -53 dBFS (dense -53), 2.2 LU quieter than dense |
| card13 | 21.2% | 751 | 1.40 | 4.59 | 19.6 / 17.9 | 0.922 / 0.889 | 0.80 / 0.64 | subject -0.001 within spread; background -0.007 lower; imaging -0.007 within spread | not shown safe: VBench lower than dense on background (-0.007); look clean; audio: no clipping, floor -53 dBFS (dense -53), 2.2 LU quieter than dense |
| card10 | 18.6% | 740 | 1.42 | 4.59 | 19.4 / 17.8 | 0.920 / 0.887 | 0.80 / 0.67 | subject -0.002 within spread; background -0.009 lower; imaging -0.007 within spread | not shown safe: VBench lower than dense on background (-0.009); look clean; audio: no clipping, floor -53 dBFS (dense -53), 2.4 LU quieter than dense |
| c@1.68 | 13.1% | 715 | 1.47 | 4.44 | 18.7 / 17.8 | 0.907 / 0.885 | 0.81 / 0.70 | subject -0.006 within spread; background -0.004 within spread; imaging -0.001 within spread | quality-safe on video: VBench not lower than dense on 3 dimensions; look clean; audio: no clipping, floor -54 dBFS (dense -53), 2.4 LU quieter than dense |
| c@1.97 | 10.1% | 700 | 1.50 | 4.38 | 18.2 / 17.5 | 0.895 / 0.876 | 0.78 / 0.70 | subject -0.006 within spread; background -0.005 within spread; imaging -0.000 within spread | quality-safe on video: VBench not lower than dense on 3 dimensions; look clean; audio: no clipping, floor -53 dBFS (dense -53), 2.5 LU quieter than dense |
| wf10 | 18.7% | 750 | 1.40 | 4.26 | 16.8 / 16.3 | 0.856 / 0.838 | 0.68 / 0.41 | subject +0.003 within spread; background -0.000 within spread; imaging -0.012 lower | not shown safe: VBench lower than dense on imaging (-0.012); look clean; audio: no clipping, floor -54 dBFS (dense -53), 4.1 LU quieter than dense |

VBench: subject consistency, background consistency and imaging quality at both forward counts, motion smoothness at 8 forwards (35 of 35 clips scored); 5 seeds, each arm paired with dense on the same seed; all on a 0-1 scale, higher is better. Rule, fixed before any figure was seen: "within spread" means the gap to dense is no larger than the dense clips' own seed-to-seed standard deviation; "lower" means beyond it and over 2 standard errors of the paired gap. Dynamic degree was not scored. The scoring host does not move the score: one clip scored on blx04 and on an exabox node gave the same motion smoothness to the last digit (task #849).

**v1.0, 8 forwards, 10 s (243 frames), seed 0, dense and the arms alternating 3 times in one job (blx04 job 809, with #794's fix).**

| arm | share kept | later-step ms | x dense | whole clip s (3 reps) | median s | x dense | PSNR dB | PCC | audio cos |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1889 | 1.00 | 16.81, 16.87, 17.10 | 16.87 | 1.00 | - | - | - |
| card13 | 19.3% | 1382 | 1.37 | 13.82, 13.79, 13.92 | 13.82 | 1.22 | 22.3 | 0.966 | 0.82 |
| card10 | 16.8% | 1357 | 1.39 | 13.87, 14.10, 13.72 | 13.87 | 1.22 | 21.7 | 0.961 | 0.81 |

Each arm's 3 repetitions give the same clip, so Sol repeats at 10 s with the fix and these quality figures are valid. No VBench on this row (one seed); its look and audio are below. Reconcile, card13: 2.19 + 10.17 + 1.46 = 13.82 s. Gap to NVIDIA's 3.7 s: 10.1 s.

**beta7 first read, 6 s, seeds 0-1 (blx04 job 814).** Weights: `10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`; identity with the served file unverified. d1 rows: #772's clips, made before #794's fix: speed only.

| forwards | arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | audio cos mean / min |
|---|---|---|---|---|---|---|---|
| 8 | dense | - | 1048 | 1.00 | 10.32 | - | - |
| 8 | d1 | - | 771 | 1.36 | 8.77 | pre-fix | pre-fix |
| 8 | card13 | 20.9% | 752 | 1.39 | 8.36 | 19.4 / 18.4 | 0.71 / 0.50 |
| 8 | card10 | 18.3% | 740 | 1.42 | 7.92 | 18.5 / 17.5 | 0.69 / 0.45 |
| 8 | wf10 | 18.5% | 751 | 1.40 | 8.59 | 13.5 / 13.4 | 0.68 / 0.56 |
| 4 | dense | - | 1045 | 1.00 | 5.91 | - | - |
| 4 | d1 | - | 770 | 1.36 | 5.13 | pre-fix | pre-fix |
| 4 | card13 | 21.1% | 752 | 1.39 | 4.56 | 18.9 / 18.1 | 0.89 / 0.88 |
| 4 | card10 | 18.5% | 742 | 1.41 | 4.54 | 18.6 / 18.0 | 0.89 / 0.89 |
| 4 | wf10 | 18.6% | 751 | 1.39 | 4.63 | 14.5 / 14.4 | 0.85 / 0.84 |

Same picture as v1.0: the tau-to-share mapping agrees within 0.3 points and the arms are different takes of the clip (first-pass PSNR 13.5-19.4 dB). No VBench on beta7 (2 seeds); its look and audio are below.

**Audio by its own quality.** The same measures for dense and for each arm, from the clips at hand (ffmpeg through `fasth3-cpu`; nobody listened). Loudness is integrated LUFS, mean of the seeds (lowest to highest); peak is the highest true peak; clipped the highest share of samples at full scale; floor the 10th percentile of 50 ms frame levels; voiced the share of 64 ms frames with a clear pitch at 80-400 Hz (an upper bound for speech, not a recogniser).

| cell | arm | clips | loudness LUFS (range) | against dense LU | true peak dBFS | clipped % | floor dBFS | voiced % |
|---|---|---|---|---|---|---|---|---|
| v1.0, 6 s, 8 forwards | dense | 5 | -38.6 (-41.9 to -35.4) | - | -11.5 | 0.000 | -48 | 9 |
| v1.0, 6 s, 8 forwards | d1 | 5 | -41.8 (-44.4 to -39.4) | -3.2 | -11.1 | 0.000 | -49 | 0 |
| v1.0, 6 s, 8 forwards | card13 | 5 | -42.1 (-44.1 to -39.7) | -3.5 | -15.8 | 0.000 | -49 | 0 |
| v1.0, 6 s, 8 forwards | card10 | 5 | -42.3 (-44.5 to -39.4) | -3.7 | -15.5 | 0.000 | -49 | 1 |
| v1.0, 6 s, 8 forwards | c@1.68 | 5 | -42.1 (-44.4 to -38.5) | -3.5 | -17.7 | 0.000 | -49 | 0 |
| v1.0, 6 s, 8 forwards | c@1.97 | 5 | -41.4 (-45.0 to -38.3) | -2.8 | -14.2 | 0.000 | -49 | 3 |
| v1.0, 6 s, 8 forwards | wf10 | 5 | -43.4 (-45.6 to -39.8) | -4.8 | -14.7 | 0.000 | -51 | 1 |
| v1.0, 6 s, 4 forwards | dense | 5 | -42.9 (-45.7 to -38.3) | - | -16.5 | 0.000 | -53 | 7 |
| v1.0, 6 s, 4 forwards | d1 | 5 | -45.2 (-48.3 to -40.6) | -2.2 | -19.8 | 0.000 | -53 | 3 |
| v1.0, 6 s, 4 forwards | card13 | 5 | -45.1 (-47.9 to -39.7) | -2.2 | -20.0 | 0.000 | -53 | 3 |
| v1.0, 6 s, 4 forwards | card10 | 5 | -45.3 (-48.0 to -40.0) | -2.4 | -22.2 | 0.000 | -53 | 3 |
| v1.0, 6 s, 4 forwards | c@1.68 | 5 | -45.3 (-48.6 to -40.3) | -2.4 | -18.3 | 0.000 | -54 | 3 |
| v1.0, 6 s, 4 forwards | c@1.97 | 5 | -45.4 (-47.8 to -41.7) | -2.5 | -19.8 | 0.000 | -53 | 2 |
| v1.0, 6 s, 4 forwards | wf10 | 5 | -47.0 (-48.1 to -45.6) | -4.1 | -20.7 | 0.000 | -54 | 0 |
| v1.0, 10 s, 8 forwards | dense | 1 | -35.8 | - | -8.1 | 0.000 | -44 | 0 |
| v1.0, 10 s, 8 forwards | card13 | 1 | -40.3 | -4.5 | -14.8 | 0.000 | -45 | 0 |
| v1.0, 10 s, 8 forwards | card10 | 1 | -40.4 | -4.6 | -14.0 | 0.000 | -45 | 0 |
| beta7, 6 s, 8 forwards | dense | 2 | -29.6 (-29.8 to -29.3) | - | -16.9 | 0.000 | -44 | 35 |
| beta7, 6 s, 8 forwards | card13 | 2 | -31.2 (-31.5 to -31.0) | -1.7 | -18.5 | 0.000 | -45 | 37 |
| beta7, 6 s, 8 forwards | card10 | 2 | -31.3 (-31.6 to -31.0) | -1.8 | -18.3 | 0.000 | -45 | 35 |
| beta7, 6 s, 8 forwards | wf10 | 2 | -31.8 (-33.6 to -30.0) | -2.2 | -18.6 | 0.000 | -44 | 13 |
| beta7, 6 s, 4 forwards | dense | 2 | -32.0 (-32.7 to -31.3) | - | -19.0 | 0.000 | -47 | 31 |
| beta7, 6 s, 4 forwards | card13 | 2 | -34.6 (-35.0 to -34.3) | -2.6 | -21.4 | 0.000 | -48 | 30 |
| beta7, 6 s, 4 forwards | card10 | 2 | -34.6 (-34.9 to -34.3) | -2.6 | -21.9 | 0.000 | -48 | 28 |
| beta7, 6 s, 4 forwards | wf10 | 2 | -35.3 (-36.6 to -34.0) | -3.3 | -22.9 | 0.000 | -47 | 18 |

What it shows: the highest clipped share of any clip, dense included, is 0.000%. The arms' floors are -3 to +0 dB from dense's. Every Sol arm is quieter than dense: by 2.8 to 4.8 LU (v1.0, 6 s, 8 forwards); 2.2 to 4.1 LU (v1.0, 6 s, 4 forwards); 4.5 to 4.6 LU (v1.0, 10 s, 8 forwards); 1.7 to 2.2 LU (beta7, 6 s, 8 forwards); 2.6 to 3.3 LU (beta7, 6 s, 4 forwards). Against dense's own seed-to-seed loudness range on the 5-seed cells (widened by 1 LU), outside it: wf10 at 8 forwards, wf10 at 4 forwards. Speech: beta7's clips have pitched sound (dense 35% voiced at 8 forwards) and card13 and card10 keep it (37% and 35%), wf10 has less (13%); v1.0's clips have little (dense 9% at 8 forwards, the arms 0 to 3%). So by these measures the arms' audio is as free of clipping and noise as dense's, and a little quieter. Quieter raw audio alone is not a fail (user msg #1202: sulphur's served export levels H3 audio). These clips were not passed through that export; task #853 passed #828's clips of the same model through it and found the gap stays (card13 3.7 LU quieter raw, 3.2 LU after export; c@1.97 4.1 and 3.6), because the export's lift ran at its +15 dB bound on dense and arm alike, with no clipping or added noise; its cause is weaker loud moments, a mild loss (sheet `/home/smarton/fasth3/private/audio-export-sheet/index.html`).

**Side-by-side look.** Sheet: `/home/smarton/fasth3/private/card-sparsity-sheet/index.html`: for every arm and seed, dense on the left and the arm on the right at the same 5 frames (first, 25%, 50%, 75%, last), full size. What was looked at, by an AI viewer (a model reading the images, with one arm spot-checked a second time), not by a person: for all 20 arm cells, a full-size 672x384 cutout of the middle frame of every seed, taken where the arm differs most from dense; and the seed-0 5-frame sheets of the six v1.0 8-forward arms and the two 10 s arms at half size. Result: no tile seam, grid, blocks, banding, smearing or broken shape in any arm, on v1.0 or beta7, at 8 or 4 forwards, 6 s or 10 s. card13, card10 and the 10 s clips stay closest to dense in layout and detail; c@1.68, c@1.97 and d1 drift a little more; wf10 is a different take (most on beta7). The only possible softness is mild: slightly smoother face fur on single seeds of c@1.68, c@1.97, card10, wf10 and d1 at 8 forwards, and slightly muddier chest fur on beta7 card13 seed 1; the viewer was not sure any of it is real. Not covered by this look: motion and flicker (nobody watched the clips play; VBench motion smoothness covers motion), frames other than the middle one on seeds 1-4, and very fine seams on the half-size sheets. The user passed the card13 cell (v1.0, 6 s, seed 0) by eye.

**Reconcile.** Whole clip = time to the end of forward 1 + later forwards + after denoise (decode, audio, file). Dense, 8 forwards: 1.36 + 7 x 1.049 (7.35) + 1.15 = 9.86 s (measured 9.85). card13: 1.37 + (1 dense forward 1.05 + 6 sparse x 0.751 = 5.55) + 0.98 = 7.90 s (measured 7.92). Per clip the residue is 0.00 s; the table shows medians of 5 seeds, so the columns add up to within 0.02 s. The sparse forwards save 6 x 298 ms = 1.79 s of the 1.94 s; the other 0.15 s is the after-denoise stage, which swung between 0.92 and 1.39 s with host load (load average about 94 on 32 cores) and is not a Sol gain. wf10's whole clip looks best at 4 forwards only because its first forward is sparse too (1.08 s to forward 1 instead of 1.36 s).

**Sources.** Read by #803 (notes in `tt-project/t803/NOTES.md`, copies in `tt-project/state/runs/3048/`): the 10Eros-Max card, https://huggingface.co/TenStrip/10Eros-Max (v1.0 paragraph: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2 ... First pass MP resolution around 0.4-0.6 will produce better quality"); ComfyUI's "Model Sparse Attention" node, `nodes_sparse_attention.py:401-446` (`keep_percent` = "Percent of key blocks each query block keeps"); VSA paper arXiv 2505.13389 and FastVideo's code and FastH3 card ("VSA-H3 at 90% sparsity" = 10% kept); SLA paper arXiv 2509.24006 and https://github.com/thu-ml/SLA (`topk=0.2,  # = 1 - sparsity`); Sol-Attn arXiv 2607.24027 (kept share 1 - Phi(tau) in theory, about 16% at tau 1.0). NVIDIA's speed claims: Sol-H3 arXiv 2609.35110 and Sol3 arXiv 2611.32562 (msg #999).

**Model card beside what we run.**

| card (v1.0) | sulphur serves | this task |
|---|---|---|
| 8-12 steps, LCM/simple | 8 forwards | 8 forwards as served, and 4 |
| 10% VSA or 13% SLA kept, all blocks, start at 0.2 | dense | arms card13, card10, c@1.68, c@1.97 (threshold stand-ins: we have no fixed-share or VSA mode) |
| first pass at 0.4-0.6 MP, then an upscale pass | single pass at 1344x768 (1.03 MP) | single pass at 1344x768; the low-res first pass and the upscaler are #808's task, not an arm here |
| (card's linked workflow: VSA keep 10, sparse from step 0, blocks 0 and 1 dense) | - | arm wf10 |

Two limits of the stand-ins: on v1.0 the card's "10% VSA" works on 4x4x4 cubes and drops the rest with nothing in its place (the file has no VSA gate layers); ours works on 64-token blocks in sequence order and always keeps a pooled term for dropped blocks.

**Weights files.** v1.0 rows: `/home/sulphur/models/v1/v1t.safetensors` on blx04, 40,222,982,712 bytes, sha256 `204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b`, read in place; the hash equals sulphur's SHA256SUMS line and the public `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors`. Sulphur's answer (note 0484ba9786aed1f2): it serves `/mnt/sulphur/models/v1/v1t.safetensors` on OM-F3-GBH01/02, not checked byte-identical to any blx04 copy, and it advises TenStrip's public file for the A/B, which is what these rows use; its motion clause is prompt text only and its sharpening is an ffmpeg filter in the streamed mp4 encode after decode, so neither changes these comparisons. beta7 rows: `10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`, identity with the served file unverified.

**Files.** Clips: `/home/smarton/fasth3/data/t807/out/v1/<cell>/<arm>/t2v_s<seed>.mp4`, cells `eros8_f158`, `eros4_f158`, `eros8_f243` (for example `.../out/v1/eros8_f158/card13/t2v_s0.mp4`); beta7 under `out/b7/`. Side-by-side sheet: `/home/smarton/fasth3/private/card-sparsity-sheet/index.html` (per arm and seed, dense beside the arm at the same 5 frames, full size, in `sheets/`; full-size cutouts in `look/`; `play.html` plays both clips together; the clips are in `mp4/`). Earlier stills: `/home/smarton/fasth3/data/t807/out/<ckpt>/stills/<cell>_<arm>_s0.png`; contact sheets `<cell>_<arm>_sheet.png` in the same folder. Tables: `tt-project/t807/eval-final.md`, `audio807.md`, `look807.json`, `fit.json`; VBench: `/home/smarton/fasth3/data/t807/vb/vbench-final.md`. blx04 broker jobs: 803 and 805 (v1.0 6 s), 807 (c@1.68, c@1.97), 809 (10 s row), 814 (beta7): 5 jobs, each at most 600 s.

**Proposals (not started).** (1) A fixed-share (top-k) mode for Sol, so "13% kept" is set directly instead of through a tau that depends on the checkpoint. (2) A per-step tau list, so early forwards keep more than late ones.

