# t414: speedups from other video DiTs that fit FastH3 Turbo on TT

2026-10-12. Desk survey only: no device jobs, no code. This updates
`tt-project/research/survey.md` (2026-09-30) and does not repeat its rejected items.
All gains are estimates unless marked measured.

## Where the time goes (measured, t407 PLAN, 768p 5 s, 4x8 Blackhole, 900 MHz clamp)

| stage | s |
|---|---|
| text encode | 0.75 |
| VAE encode | 0.24 |
| denoise (4 steps) | 5.84 (1.46 s/step; steady step 1.22 s, preamble 0.2 s) |
| VAE decode | 1.01 (device 0.50, readback_join 0.40, residual 0.41 of overlapped wall) |
| audio | 0.08 |
| total | 7.96 |

- Targets: 10 s 1080p in 7 s, and 6 s in 5 s. At 10 s, dense denoise is about 12 s (about 3 s/step).
  With VSA at 0.9 sparsity it is about 7.8 s (t209: 1.94 s/forward). Denoise is still the main
  cost, and attention is most of it.
- Turbo 4x8 preset today: TP4 x SP8, exp ring joint SDPA (HiFi2, bf16), `trace_denoise` off,
  `use_persistent_ccl_buffers` off. There is no FAST knob, because #58512 is not merged.
- Already rejected, not revisited here: conv3d vol2col reuse, norm+SiLU fold into conv3d, conv VAE
  LoFi, v1.2 adapter fused into bf16, K/V bfp8 (-2.4 dB), Ulysses-only SP, feature caching.

## Ranked ideas

| # | idea | source | TT mapping | stage | expected gain | quality risk | effort |
|---|---|---|---|---|---|---|---|
| 1 | **Run the Turbo-SLA LoRA with a block-sparse mode that does exactly what it was trained on** | LightX2V `Minimax-h3-Turbo-SLA` v0.1 (sparsity 0.85, sage2); `sla_util.get_block_map`; TurboDiffusion's trainable SLA | Reuse the #409 VSA ring kernel, but swap the selection rule: 1D raster 64-token blocks (no 4x4x4 cubes), smooth-K mean pooling (`k - mean(k)`), plain top-k per Q block, no coarse branch, no gate. Blocks of 64 are 2x32 tile rows. Selection is a small matmul plus top-k on device and stays SP-local. | denoise | At 10 s, about 1.6-2x per step; fasth3-opt VSA measured 2.0x/step at 15 s. At 5 s, about 1.2-1.4x, because the ring and non-attention parts dominate. | **Lowest of all sparse options**: the LoRA was trained with this mask, so it does not depend on a training-free mask behaving well on the dense-trained v1.0. Not yet checked: whether LightX2V exempts text/audio rows from the mask. | M: geometry plus selection change on the #409 kernel; LoRA has the same layout as v1.0 (rank 128, alpha 128, q/k/v/out/ff, 50+2 blocks), so the existing fuse path loads it. |
| 2 | **K/V movement that knows about sparsity** | #50937 notes "the ring all-gather still rotates every shard"; Ulysses in LightX2V/xDiT; STA/VSA papers (compute only) | At 85-90 % sparsity the ring still moves all K/V over 8 SP chips, so communication becomes the floor. Options: (a) all-gather pooled K first (1/64 of K), pick blocks, then fetch only the selected K/V blocks over the fabric (point-to-point, not ring); (b) skip ring hops whose shard has no selected block for any local Q (cheap version of (a)); (c) hybrid Ulysses-2 x ring-4 (14 heads/TP shard split in 2 = 7) to halve ring length. | denoise (attention comm) | Unknown until the comm share is measured at sparsity. If K/V movement is 30-40 % of the sparse attention time, (b) recovers a part and (a) most of it. | None: same math, only data movement changes (bit-identical for (b) and (c) up to the reduction order). | M for (b), L for (a) and (c). Start with a host model of bytes per hop at 0.85-0.9 sparsity. |
| 3 | **VAE decode output path** (= t407 PLAN task 3) | #55595 (zero-copy readback, async stitch: -30 %, bit-identical); #58629 (one preallocated canvas); LightX2V `vae_decode_parallel` | The Turbo branch already has #56922's readback path, yet 0.81 s of the 1.01 s is host side (readback_join plus residual). The output is read back as FLOAT32 (1,3,28,768,1344) per wave (0.30 GB) even though the pipeline asks for yuv420. Convert to uint8/yuv420 on device before readback (4x fewer bytes), overlap the readback with the next wave, and write into one preallocated canvas. Balance 196 units over 32 chips (now 28 per wave, 4 idle). | VAE decode | About 0.4-0.6 s at 5 s, roughly 2x that at 10 s. The unit balancing adds about 0.06 s. | None if the conversion matches the host rounding; check bit-identity of the frames. | S-M |
| 4 | **Device upscale 768p to 1080p** (= PLAN task 4) | LightX2V and LTX run the upscale on GPU; LTX-2 has a latent upsampler | Host bicubic took 6.9 s at 10 s. A separable bicubic is two small matmuls per frame (fixed weight matrices), which fits tiles well; or upscale latents before decode. | post | Several seconds at 10 s 1080p; needed to reach the 1080p target at all. | Low for pixel bicubic (match the host to about 1 LSB). Higher for a learned latent upsampler (none exists for H3). | S |
| 5 | **Trace plus persistent CCL buffers for the Turbo 4x8 denoise** | tt_dit LTX traces on 4x8 (`LTX_TRACED=1`); #59723 (AdaLN schedule cache before trace); Wan/Flux in tt_dit trace | Turn on `trace_denoise` and `use_persistent_ccl_buffers` in the 4x8 preset. Today the dense 5 s step is compute-bound, so the gain is small. Once #1 cuts attention compute, dispatch and CCL setup become a larger share. Needs the sparse block map to be device-resident and its size fixed (trace-safe), as #57905 did for sparse_sdpa_msa. | denoise | Small now (preamble plus gaps, about 0.2-0.3 s at 5 s). After sparsity, likely 5-10 % per step. | None (bit-identical). | S-M |
| 6 | **#58512 FAST kernels, re-tuned for H3 sequence lengths** | #58512 (-14 % default, -26 % with FAST at 15 s; OPEN); #58677 (per-phase SDPA fidelity, bf8 block weights); #59523 (SDPA precision recipes STANDARD/FAST) | Fixed-offset softmax and LoFi PV in the ring SDPA; block sizes chosen for about 49k (5 s) and 75k (10 s) tokens. STANDARD recipe from #59523 is the quality-safe base. | denoise | 5-15 % per step on top of sparsity (estimate; the 15 s numbers came from a dense 50-step run). | Medium: FAST knobs are lossy; FP8 (#59880) already showed clip PSNR 20-24.5 dB. Only the STANDARD parts are likely neutral. | M (mostly rebase and measure) |
| 7 | **Reuse the block map across steps or neighbouring layers** | SLA, Sparse-VideoGen and VSA papers observe stable attention patterns; LightX2V recomputes every call | Compute selection once per step (or every 2nd layer) and reuse it. Cuts the pooling and top-k work and makes the map trace-safe. | denoise | Small (selection is a few % of attention). Mostly an enabler for #5. | Low-medium: the LoRA saw per-call maps; must be checked with PSNR against per-call maps. | S |
| 8 | **bf8 weights with rotation (QuaRot/ConvRot style)** | ComfyUI "MiniMax H3 Fused Turbo" uses INT8 ConvRot (Hadamard, group 256) for the DiT and the VAE; LightX2V fp8 DiT and VAE | Blackhole has bf8 block-float, not int8. A Hadamard rotation of V and O folds exactly into the weights (v' = vR, W_o' = R^T W_o). Other linears cannot fold through AdaLN modulation or SwiGLU, so they would need an online rotation. Goal: make bf8 quality-neutral, then use LoFi matmuls (as LTX's `all_bf8_lofi`). | denoise, VAE | Matmul time down maybe 20-30 % on the linears; with sparsity the linears are the largest remaining part. | Medium-high: needs the 5-seed check. Earlier bf8 tries were not neutral. | L (research tier) |
| 9 | **Text encoder trace or bf8** | tt_dit LTX traces Gemma; LightX2V offloads it | Trace the encoder forward; it runs once per video. | text encode | 0.1-0.3 s (the t397 v1.0 run took 0.38 s, PLAN 0.75 s). | None for trace. | S |

## Not recommended (and why)

- **Step caching (TeaCache, MagCache, DPCache) at 4 steps.** These skip or reuse steps when outputs
  change slowly. With 4 large steps there is nothing slow to skip; MagCache and DisCa report error
  growth on distilled models, and DisCa's fix needs training. LightX2V's own 4-step configs set
  `NoCaching`. Expected gain about 0.
- **3 steps with a 4-step adapter.** Same problem: the adapter is trained for its schedule.
- **Training-based VAE speedups** (Flash-VAED: about 6x decode via a pruned, distilled decoder;
  LightVAE/LightTAE: Wan only). Both need GPU training we do not have, and none exists for H3.
- **CFG-parallel.** Turbo runs without CFG.
- **Offload.** A GPU memory trick; the 4x8 holds the model.
- **Ulysses-only SP.** Already rejected in the 09-30 survey: 56 heads do not split cleanly over 32
  chips. The Ulysses-2 x ring-4 hybrid in #2 is a different, smaller change.

## Notes on what others do (for context)

- **Wan 2.x + LightX2V:** 4-step distill (rCM/DMD), SageAttention 2/3 (int8 QK, fp8 PV), radial
  and SLA sparse attention, fp8 DiT and VAE, Ulysses SP, parallel VAE decode, offload. TurboDiffusion
  combines SageAttention, trainable SLA, rCM and W8A8 for 100-200x over the 50-step baseline.
- **HunyuanVideo/FastVideo:** STA (sliding tile attention: fixed 3D windows, tile-aligned) and VSA
  (trainable coarse-to-fine block sparse). VSA is what fasth3-opt ported; STA's fixed windows map
  to #50937's frame mask.
- **LTX-Video / LTX-2:** small latent (high compression VAE), few-step distill, latent upsampler.
  tt_dit LTX already traces on 4x8 and has bf8/bf4 LoFi quant profiles.
- **CogVideoX:** 3D full attention with CFG; speedups come from PAB/caching and SP. Little new for
  a 4-step model.
- **tt_dit on TT:** ring joint SDPA over SP, TP on heads, trace (LTX, Wan, Flux, SD3.5), bf8
  quant presets (LTX, Wan), tiled and data-parallel VAE decode. H3 Turbo lacks trace on 4x8 and any
  quant preset.

## Top 3 as follow-ups

1. SLA-exact sparse mode with the Turbo-SLA LoRA, A/B against #409 VSA on v1.0 (idea 1).
2. Sparsity-aware K/V movement, host model first (idea 2).
3. VAE decode output path: uint8/yuv420 on device, overlapped readback, one canvas (idea 3, PLAN task 3).

## Sources

- Turbo-SLA LoRA: https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA (header read: 624 tensors,
  rank 128, alpha 128, bf16; no linear-attention weights).
- LightX2V SLA block map: https://github.com/ModelTC/LightX2V, `lightx2v/common/ops/attn/utils/sla_util.py`
- ComfyUI MiniMax H3 Fused Turbo (SLA 0.9, INT8 ConvRot): comfyui-wiki news, 2026-09-03.
- TurboDiffusion: https://arxiv.org/abs/2512.16093
- MagCache: https://arxiv.org/abs/2506.09045 ; DisCa: https://arxiv.org/abs/2602.05449
- Flash-VAED: https://arxiv.org/abs/2602.19161 ; LightVAE/LightTAE: LightX2V Autoencoders README.
- tenstorrent/tt-metal PRs: 50937, 55595, 56922 (merged into the Turbo lineage), 57905, 58512,
  58629, 58677, 59523, 59723, 59880, 60209 (#194, untouched).
- Local: `tt-project/t407/PLAN.md`, `tt-project/research/survey.md`,
  `tt-project/research/denoise_plan.md`, `models/tt_dit/models/MiniMaxH3.md`,
  `models/tt_dit/models/transformers/ltx/quant_config.py`,
  `models/tt_dit/pipelines/minimax_h3/vsa_geometry.py`,
  t409 worktree `pipeline_minimax_h3.py` (4x8 preset), `tt-project/t397/logs/run_t2va_s0_v10.log`.
- Glean and the claude.ai connectors were not available (they need authorization), so no internal
  Slack/Confluence threads were searched.
