{{ANSWER}}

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

All rows: t2v, 1344x768, blx04 Galaxy 4x8, code 57a5048bffc1 (60a701ca plus #794's Sol fix a182fbb4a6a5 and 9142aca30618, so every Sol row here, 6 s and 10 s, has the fix). PSNR, PCC and audio cosine are against the dense clip of the same seed and checkpoint. Gate: PSNR >= 23 dB and audio cosine >= 0.88. "x dense" is the speed-up of a sparse step. NVIDIA's bar for Sol (msg #999) is 1.55x a sparse step: no arm reaches it, the best is 1.50x.

**v1.0, 8 forwards, 6 s (158 frames), seeds 0-4.** Weights: `/home/sulphur/models/v1/v1t.safetensors` on blx04 (= TenStrip's public `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` by sha256).

| arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | PCC mean / min | audio cos mean / min | VBench vs dense | verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1049 | 1.00 | 9.85 | - | - | - | - | reference |
| d1 | 23.4% | 772 | 1.36 | 7.79 | 17.6 / 15.7 | 0.882 / 0.820 | 0.74 / 0.54 | {{vb8.d1}} | {{v8.d1}} |
| card13 | 21.1% | 751 | 1.40 | 7.92 | 21.0 / 19.6 | 0.946 / 0.927 | 0.79 / 0.58 | {{vb8.card13}} | {{v8.card13}} |
| card10 | 18.5% | 740 | 1.42 | 7.80 | 20.6 / 19.4 | 0.941 / 0.923 | 0.78 / 0.57 | {{vb8.card10}} | {{v8.card10}} |
| c@1.68 | 13.0% | 715 | 1.47 | 7.66 | 19.5 / 18.7 | 0.925 / 0.910 | 0.76 / 0.57 | {{vb8.c168}} | {{v8.c168}} |
| c@1.97 | 10.0% | 699 | 1.50 | 7.77 | 18.8 / 18.6 | 0.913 / 0.900 | 0.76 / 0.71 | {{vb8.c197}} | {{v8.c197}} |
| wf10 | 18.7% | 751 | 1.40 | 7.72 | 15.5 / 14.5 | 0.809 / 0.764 | 0.72 / 0.51 | {{vb8.wf10}} | {{v8.wf10}} |

**v1.0, 4 forwards, 6 s (158 frames), seeds 0-4.** Same weights file.

| arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | PCC mean / min | audio cos mean / min | VBench vs dense | verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1050 | 1.00 | 5.83 | - | - | - | - | reference |
| d1 | 23.6% | 772 | 1.36 | 4.62 | 19.9 / 18.1 | 0.927 / 0.895 | 0.81 / 0.72 | {{vb4.d1}} | {{v4.d1}} |
| card13 | 21.2% | 751 | 1.40 | 4.59 | 19.6 / 17.9 | 0.922 / 0.889 | 0.80 / 0.64 | {{vb4.card13}} | {{v4.card13}} |
| card10 | 18.6% | 740 | 1.42 | 4.59 | 19.4 / 17.8 | 0.920 / 0.887 | 0.80 / 0.67 | {{vb4.card10}} | {{v4.card10}} |
| c@1.68 | 13.1% | 715 | 1.47 | 4.44 | 18.7 / 17.8 | 0.907 / 0.885 | 0.81 / 0.70 | {{vb4.c168}} | {{v4.c168}} |
| c@1.97 | 10.1% | 700 | 1.50 | 4.38 | 18.2 / 17.5 | 0.895 / 0.876 | 0.78 / 0.70 | {{vb4.c197}} | {{v4.c197}} |
| wf10 | 18.7% | 750 | 1.40 | 4.26 | 16.8 / 16.3 | 0.856 / 0.838 | 0.68 / 0.41 | {{vb4.wf10}} | {{v4.wf10}} |

VBench here is partial: subject consistency, background consistency and imaging quality at both forward counts, motion smoothness at 8 forwards; 5 seeds, paired with dense. "Within spread" means the gap to dense is no larger than the dense clips' own seed-to-seed spread.

{{V10S}}

{{BETA7}}

**Stills.** One contact sheet per arm (dense beside the arm at mid clip, 5 seeds). I viewed all 12 v1.0 sheets. No arm shows blur, blocks or broken shapes. card13 and card10 keep dense's layout in every seed, with small changes in pose and breath steam; c@1.68 and c@1.97 drift a little more (the fox moves in some seeds); d1 drifts more again at 8 forwards; wf10 is a different take of the scene in every seed. So the low PSNR comes from a different but clean clip, not a damaged one. The sheets are single mid-clip frames at half size: they cannot show fine-detail loss or motion faults, which is what VBench is for. {{STILLS_B7}}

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

**Files.** Clips: `/home/smarton/fasth3/data/t807/out/v1/<cell>/<arm>/t2v_s<seed>.mp4`, cells `eros8_f158`, `eros4_f158`, `eros8_f243` (for example `.../out/v1/eros8_f158/card13/t2v_s0.mp4`); beta7 under `out/b7/`. Stills: `/home/smarton/fasth3/data/t807/out/<ckpt>/stills/<cell>_<arm>_s0.png`; contact sheets `<cell>_<arm>_sheet.png` in the same folder. Tables: `tt-project/t807/eval-final.md`, `vbench-v1.md`, `fit.json`. blx04 broker jobs: {{JOBS}}.

{{FOLLOWUPS}}
