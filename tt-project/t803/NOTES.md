# t803: 10Eros-Max card settings, arms for #772, and the Sol-H3 x2 latent upscaler

Research only (no device job, build or code change). Written 03:25 PST 11-27. Times PST.
Local copies of every source are in `tt-project/state/runs/3048/` (`card/`, `src/comfyui`, `src/ck`, `src/sana`, `src/lbh`).
`file:line` cites below were re-checked with grep after writing.

## Short answer
- The card's percent is the share **kept**, not dropped. "10% VSA" = each group of 64 video tokens attends to its
  best 10% of groups; "13% SLA" = each 64-token block keeps its best 13% of key blocks. "Start at 0.2" = dense for
  the first 20% of the schedule: 2 of 8 forwards, 1 of 4. "All blocks" = no transformer block is held dense.
- Our tree can copy the start point and "all blocks" exactly. It cannot copy the selection rule: we only have a
  threshold (tau), no fixed-percent mode and no VSA mode. Nearest settings: tau 1.13 (about 13% kept), tau 1.28
  (about 10% kept).
- Upscaler: yes, it is public. NVIDIA has none of its own: Sol-H3 downloads the community model
  `LBH-123-AI/Minimax_h3_latent_Upscaler` (Hugging Face, not gated). It is not on this host yet.

## A.1 The card
URL https://huggingface.co/TenStrip/10Eros-Max (repo sha 875036a9, last changed 2026-11-21), README, the
"v1.0" paragraph, README line 25, verbatim:
> Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2. Using an
> upscale pass like in the workflows is still optimal but single pass is better than the beta7 version. First pass MP
> resolution around 0.4-0.6 will produce better quality.

The relayed quote is accurate. Other lines of the same card that bear on it:
- line 36: "12/3 shift, 8 step Euler/Simple or Er/SGM to start with on "8stepTurbo" versions."
- line 38 (beta_7): "...the need for VSA and 90% sparsity..." : the author calls the same setting "90% sparsity"
  there, so "10% VSA sparsity" in line 25 is 10% kept.
- lines 19-20: the workflow it links,
  https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized

## A.2 What the numbers mean (primary sources)
The card assumes ComfyUI. The option is read by ComfyUI's core node "Model Sparse Attention"
(`BlockSparseAttention`), file `comfy_extras/nodes_sparse_attention.py` (ComfyUI at 7c78b56), on the
`comfy_kitchen` kernel `backends/eager/sol_attn.py` (v0.2.42).

| card words | node setting | meaning | cite |
|---|---|---|---|
| "10% VSA sparsity" | method `vsa`, `keep_percent` 10 | "Percent of video cubes each query cube keeps; FastH3-VSA checkpoints are trained at 10." A cube is 4x4x4 = 64 video tokens. | nodes_sparse_attention.py:23, 407-408 |
| "13% SLA sparsity" | method `sla`, `keep_percent` 13 | "Percent of key blocks each query block keeps exactly (sinks and the diagonal ride on top)." A block is 64 tokens. | :21, 401-402 |
| percent -> kernel | | `topk_ratio = keep_percent / 100` | :446 |
| "start at 0.2" | `start_percent` 0.2 (the node default) | "Percentage point when sparse attention begins. Before this point, attention stays dense." Turned into a noise level with `percent_to_sigma`; a step is dense while its sigma is above it. | :416-417, :355, :94 |
| "on all blocks" | `dense_blocks` empty (the default) | no transformer block is forced dense | :420, :101 |

Kernel (`sol_attn.py`): the top-k count is `round(ratio * n)` key blocks per query block (:99), chosen per head from
the mean score of each key block; text/condition "sink" blocks are always exact and do not use up the budget (:215);
the query's own block and its neighbours are also forced exact. In `sla` mode every dropped block still adds one
pooled term (:4); in `vsa` mode the node passes `tail=False`, which drops that pooled term (:145;
nodes_sparse_attention.py, the `extra = {"tail": False, ...}` line in `h3_sparse_attention`).

Papers and official repos:
- VSA: "Faster Video Diffusion with Trainable Sparse Attention", https://arxiv.org/html/2505.13389. Sec. 2.2: cubes
  of (4,4,4) = 64 tokens; "selecting the Top-K entries per row" of a coarse attention over pooled cubes; gates from
  "linear projections of the input hidden states". Sec. 3.2: "87.5% sparsity (K=32 out of 256 cubes)": sparsity =
  share dropped. Code https://github.com/hao-ai-lab/FastVideo,
  `fastvideo/attention/backends/video_sparse_attn.py`: `ceil((1 - sparsity) * num_blocks)`.
  FastVideo's FastH3 card (https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree):
  "trained with data-free DMD2 and VSA-H3 at 90% sparsity" = 10% kept.
- SLA: "SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention",
  https://arxiv.org/html/2509.24006. Sec. 4: "the top k_h% positions are marked as critical"; Sec. 6.1: block size
  64. Code https://github.com/thu-ml/SLA, README Usage: `topk=0.2,  # = 1 - sparsity`. So the percent is the share
  kept per query block.
- Sol-Attn: https://arxiv.org/html/2607.24027. Sec. 3.1, Eq. 4: threshold = mean + beta x standard deviation of the
  query block's row of block scores; kept share "rho_G(beta) := 1 - Phi(beta)" (about 16% at 1.0). Sec. 3.2: skipped
  blocks stay in as pooled terms. Sec. 4.1: 64x64 blocks; "dense attention during the first 20% of denoising steps
  and in the first layer as a warm-up": the source of the node's 0.2 default. ComfyUI's tooltip agrees: "1.0 keeps
  ~16% of key blocks exact, 1.5 ~7%, 2.0 ~2.7%" (nodes_sparse_attention.py:398).
(The three papers and the FastVideo and SLA repos were read through a fetch agent; quotes as it returned them.)

"Start at 0.2" in steps. ComfyUI: `percent_to_sigma(p) = time_snr_shift(shift, 1 - p)` with
`time_snr_shift(a, t) = a*t / (1 + (a-1)*t)` (`comfy/model_sampling.py:289-292, 336`). Shift 12 gives sigma 0.9796.
The "simple" schedule (`comfy/samplers.py:645`) is uniform in t, then shifted:
- 8 forwards: sigmas 1.0, 0.988, 0.973, ... : the first **2** forwards are dense.
- 4 forwards: sigmas 1.0, 0.973, 0.923, 0.8 : the first **1** forward is dense.
- 12 forwards: the first 3.
Our scheduler uses the same grid and the same shift formula (`scheduler.py:34` in the t772 worktree, VIDEO_SHIFT
12), so the step counts carry over exactly.

Two things the card's text leaves out:
- v1.0 has no VSA gate layers. I read the header of `10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` (40.2 GB, by
  HTTP range, header only): 534 tensors, none named `to_gate_compress`. The node then warns "the model has no
  to_gate_compress layers; running the fine stage without the coarse branch" (:371). So on v1.0 "10% VSA" is plain
  top-10% cube attention with nothing standing in for the dropped 90%. The local beta7_fix1 file has none either
  (532 tensors, 0 matches).
- The linked workflow does not use the card's own numbers. `H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json` sets the node
  to `vsa`, keep 10, **start 0, end 1, blocks 0 and 1 dense**. Its notes say: "Sparsity: bypassing Sparse improves
  ErosMax v1 final quality at a cost in time and memory". So the author does not claim sparse is free of quality cost.

## A.3 Our tree (read only; t772 worktree, head 25085da5ae65)
Settings: `models/tt_dit/pipelines/minimax_h3/policy.py:64` (`SolSchedule`) and `:81-91`: `H3_SOL_ATTN=1`,
`H3_SOL_TAU` (default 1.0), `H3_SOL_DENSE_STEPS` (default 1), `H3_SOL_DENSE_LAYERS` (default 2, a count of leading
blocks), `H3_SOL_SINKS` (default on). Routing: 64-token blocks (`sol_kernels/sol_pool_units.hpp:21`), threshold
"q.mean + tau * sqrt(q^2.variance + epsilon)" (`sol_kernels/sol_route_compute.cpp:282`): the Sol-Attn rule, with the
pooled term for dropped blocks (`sparse_ring_streaming.hpp:961`).

| card setting | ours | exact? |
|---|---|---|
| start at 0.2 | `H3_SOL_DENSE_STEPS=2` at 8 forwards, `=1` at 4 forwards | yes |
| all blocks | `H3_SOL_DENSE_LAYERS=0` | yes |
| exact text/condition rows (node default) | `H3_SOL_SINKS=1` | yes in kind |
| 13% SLA (fixed top 13% per query block and head) | `H3_SOL_TAU=1.13` | no: a threshold, about 13% on average (1 - Phi(1.13) = 0.129); the share varies by block and head |
| 10% VSA (4x4x4 cubes, top 10%, no pooled term, no gate on v1.0) | `H3_SOL_TAU=1.28` | no: about 10% kept (1 - Phi(1.28) = 0.100), but our blocks are 64 tokens in sequence order, not cubes, and we always add the pooled term |

Missing in our tree: (1) a fixed kept-share (top-k) mode; (2) VSA's cube ordering of video tokens and a switch to
drop the pooled term; (3) a start point by noise level (we have a step count, which is enough at 4 and 8 forwards).
The kept share is the only open reading (percent kept is settled by the code), so there is one arm per card number,
plus one arm for the workflow's own settings.

## A.4 Arms for #772 (10Eros-Max, 1344x768; one arm per broker job as its chain does, <= 600 s each)
Names follow #772's (`dense`, `d1`, `hf`). Each arm runs at 8 forwards (cell eros8) and 4 forwards (eros4).

| arm | env | dense forwards (8 / 4) | dense blocks | share of attention kept, 8 / 4 forwards |
|---|---|---|---|---|
| dense | `H3_SOL_ATTN=0` | all | all 50 | 100% / 100% |
| d1 (our current Sol default) | `H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=2 H3_SOL_SINKS=1` | 1 / 1 | 0,1 | 29% / 40% |
| hf (HyperFlow's recipe; at 4 forwards #772 runs hf1 with 1 dense step) | `H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 H3_SOL_SINKS=0` | 2 / 1 | 0,1 | 40% / 40% |
| card13 (card: 13% SLA, all blocks, start 0.2) | `H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_LAYERS=0 H3_SOL_SINKS=1` and `H3_SOL_DENSE_STEPS=2` (eros8) or `=1` (eros4) | 2 / 1 | none | 35% / 35% |
| card10 (card: 10% VSA, all blocks, start 0.2) | same with `H3_SOL_TAU=1.28` | 2 / 1 | none | 33% / 33% |
| wf10 (the linked workflow: 10%, start 0, blocks 0,1 dense) | `H3_SOL_ATTN=1 H3_SOL_TAU=1.28 H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=2 H3_SOL_SINKS=1` | 0 / 0 | 0,1 | 14% / 14% |

Share kept = [dense forwards + sparse forwards x (dense blocks/50 + (1 - dense blocks/50) x p)] / forwards, with
p = 16%, 13%, 10% for tau 1.0, 1.13, 1.28 (the Sol-Attn formula). It counts key blocks attended exactly. Add about
3 points on sparse calls for the always-exact text rows (ComfyUI's "~3% cost", :431). It is not a time share: at tau
1.0 a sparse step is 1.36x faster at 6 s, not 5x, because routing and fixed costs stay. The job should log the
measured kept share of each arm so the tau-to-percent mapping is checked, not assumed.

Quality check: seeds 0-4, same prompts as #772, each arm against the dense clip of the same seed, task and forward
count: video PSNR and PCC, audio waveform cosine; #772's fixed gate (PSNR >= 23 dB, audio cosine >= 0.88, stills
with no visible loss). Dense rows for seeds 0 and 1 exist (blx04 jobs 703, 720); seeds 2-4 need dense too.

What to expect, from #772's own rows (`tt-project/t772/RESULTS.md`, 6 s, seeds 0 and 1): d1 and hf on 10Eros-Max
score PSNR 16.4-20.2 dB, below the 23 dB gate. card13 and card10 keep less than those arms on sparse steps and hold
no block dense, so by PSNR they are unlikely to do better. They are worth one run because the card's claim is about
looks, not PSNR, and because of the model-file gap below.

Model-file gap: the card's advice is for **v1.0**. #772 tests `10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`
(the only 10Eros file under `~/models`). Sulphur serves "10Eros-Max V1" (`ltx_server/model_codes.py:56`,
`h3.py:126-127`: 8 forwards for jobs, 4 for stream clips). The v1.0 file is not under `~/models` or `~/fasth3/data`
(depth 6). An arm that answers "is the card's setting safe on what sulphur serves" needs the v1.0 file (public,
40.2 GB) and its weight cache.

Also found, not an arm: NVIDIA's own 4-forward H3 recipe (Sol-H3-ComfyUI,
`sol_h3_engine/runtimes/h3_bf16/runtime/config.py:52-53`) uses 1 dense step, block 0 dense only, and a **rising tau
per step: 1.0, 1.25, 1.5**, with text and audio tokens as sinks. Our tree has one tau for all steps.

## B.1 The card's first-pass advice
Same README line 25: "Using an upscale pass like in the workflows is still optimal but single pass is better than the
beta7 version. First pass MP resolution around 0.4-0.6 will produce better quality."
The linked workflow (`H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`): pass 1 = 8 forwards (lcm, simple) at a low
resolution (set to 0.3 MP; its notes say "try 0.4 or 0.5 MP for pass 1"); then the node
`MinimaxH3LatentUpscalerNode2D` from https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler with
`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`, to the final size; then pass 2 = 3 forwards at denoise 0.3
(`BasicScheduler` linear_quadratic, 3, 0.3), on the same 10Eros model. By ComfyUI's code
(`comfy_extras/nodes_custom_sampler.py:38-41`, `comfy/samplers.py:711`) pass 2 starts at noise level about 0.81 and
steps 0.81 -> 0.62 -> 0.35 -> 0 (my arithmetic from that code).
So the upscaler the card means is LBH's learned latent upscaler, 2D variant.

## B.2 NVIDIA's "learned H3 x2 upscaler": published, and it is the same LBH model
- Sol-H3 paper (arXiv 2609.35110; local copy `/home/smarton/fasth3/data/t775/web/solh3.txt`, section
  "Cross-resolution two-stage generation"): "the learned H3 x2 upscaler first raises the draft resolution, and the
  translator then maps that representation to LTX at the same pixel resolution."
- Code: https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3 (commit 1006b6a2, 2026-11-25).
  `Sol-H3-RTX5090/configs/checkpoints.json:119-125`: key `h3_upscaler_checkpoint`, repo
  `LBH-123-AI/Minimax_h3_latent_Upscaler`, file `minimax_h3_latent_upscaler_3d_bf16.safetensors`, 690,592,992 bytes.
  `configs/dependencies.json`: model code from the LBH GitHub repo, `nodes/minimax_h3_latent_upscaler_3d.py`.
  NVIDIA ships no upscaler weights of its own.
- Weights: https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler , public, **not gated**, card license
  apache-2.0 (repo sha 85a01870, 2026-11-10). Files: 3D `..._3d_conv_v1_bf16.safetensors` 690.6 MB (sha256 4f57821f...,
  the same hash NVIDIA pins), fp16 690.6 MB, fp32 1.38 GB; 2D `..._2d_conv_v1_bf16.safetensors` 364.3 MB, fp16
  364.3 MB, fp32 728.7 MB. Code license: MIT (LICENSE in the GitHub repo). Note: NVIDIA's
  `THIRD_PARTY_NOTICES.md:16` says the older revisions it pins declared no license; the current ones do.
- Pipeline code that calls it: `Sol-H3-RTX5090/runtime/stage2_ops/h3_upscale.py` (called from `runtime/stage2.py`);
  settings `configs/default.json:36-37` (`upscale_before_adapter: true`, `upscale_ratio: 2.0`).
- Shapes (`h3_upscale.py:24-27`): in (1, 24, 37, 24, 42) = 672x384, 37 latent frames; out (1, 24, 37, 48, 84) =
  1344x768. Only height and width double; frames and the 24 channels stay.
- After it: NVIDIA does **not** run H3 again. An H3-to-LTX adapter (194.76M parameters) turns the latent into an LTX
  one, then 3 LTX-2.5 steps at 1344x768 (paper, same section; `models/minimax_h3/README.md:75-78`). All LTX work is
  stopped for us (user #978), so only the upscaler is usable now, followed by H3 steps as the card does.
- On this host: no H3 upscaler file under `~/models`, `~/fasth3/data` or `/mnt/MLPerf/huggingface` (bounded finds).
  The HF repo answered without a login, so no gated-access step is needed.
- ComfyUI 0.44 also carries a native loader for it: `comfy/ldm/minimax/latent_upscaler.py:99`, node
  `MiniMaxH3LatentUpscaleWithModel` (`comfy_extras/nodes_minimax_h3.py:669`).

## B.3 Running it on TT, and what the card backs
Model (`src/lbh/nodes/minimax_h3_latent_upscaler_3d.py:215-242`, defaults :381-382): conv in 24 -> 512; 12 residual
blocks at the input size; one trilinear resize; 12 residual blocks at the output size; conv out 512 -> 24. A block is
GroupNorm(32), SiLU, 3x3x3 conv, a small Linear on the scale factor, GroupNorm, SiLU, 3x3x3 conv; every second block
is followed by a depthwise temporal conv (5,1,1) and a 1x1x1 conv. No attention in the released config. 345M
parameters (3D), 182M (2D: 2D convs plus temporal 1D convs). LBH's README: the 2D model is the better one at most
scales; the 3D one wins at the scales it was trained on (2x, 2.25x, 2.5x, 4x).
- Ops needed on TT: 3D conv at 512 channels, GroupNorm, SiLU, depthwise temporal conv, a x2 resize, one Linear: the
  same family as our VAE decoder blocks. Nothing new in kind (assumption: grouped temporal conv needs a check).
- First cost guess (my arithmetic, not measured): 48 convs of 512x512x27 weights; 12 blocks over 37x24x42 cells and
  12 over 37x48x84 give about 32 trillion multiply-adds at NVIDIA's shape (37 latent frames); it grows in step with
  the frame count. NVIDIA reports the
  upscaler plus adapter at 2.8% (RTX 5090) to 3.8% (Spark) of its pipeline time. On the host CPU in torch it would
  take tens of seconds: fine for a quality test, not for serving. Serving needs a TT port.
- 0.4-0.6 MP at 16:9 on our grid (16x per side): 864x480 = 54x30 cells, 960x544 = 60x34, 1056x608 = 66x38, against
  our low-res pass at 672x384 = 42x24 (0.26 MP, the size NVIDIA uses) and full size 84x48. Tokens per frame: 40%,
  51%, 62% of full size, against 25% for ours. Only 672x384 doubles exactly to 1344x768; the card's sizes need
  1.27x-1.56x per side, which the LBH 2D model supports (any 1.0x-4.0x) and plain x2 does not.
- Recipe difference. Card and NVIDIA: **finish** a whole short generation at low resolution (8 or 4 forwards), upscale
  the clean latent with the learned model, add noise back to about 0.8, then 3 forwards at full size. Ours (#789,
  `MINIMAX_H3_LOWRES_STEPS=k`): k forwards at 672x384 of one schedule, a plain trilinear x2 of the estimate at step
  k (`pipeline_minimax_h3.py:690` in the t789 worktree at d2306e205dc8; the function now takes any low-res
  size, not only half), noise back to that step's level, then the remaining
  forwards at full size.
- What the card backs: a low-res first pass, yes; but with a learned upscaler and with the low-res pass run to the
  end, and at 0.4-0.6 MP rather than 0.26. It does not back switching after 1 or 2 forwards with plain
  interpolation. NVIDIA backs 0.26 MP and x2, with the learned upscaler.
- Recommendation for #789: (1) swap the trilinear x2 for the LBH 3D model (x2 is its trained scale), run on the host
  in torch first, same seeds, and compare with the trilinear arm; (2) add a "finish low-res, then refine" arm: all
  low-res forwards to the end, learned x2, noise back to about 0.8, then 2 or 3 full-size forwards (at 8 forwards
  that is k=5 in today's switch: full-size forwards start at 0.878); (3) port the upscaler to TT only if (1) or (2)
  passes the quality gate.

## Assumptions (no cite; they set no arm)
- That v1.0 behaves like beta7_fix1 under sparse attention. Not known; the card says v1.0 single pass "is better
  than the beta7 version".
- That the upscaler's grouped temporal conv maps onto an existing TT conv path.
- The TT cost of the upscaler: not measured anywhere.
