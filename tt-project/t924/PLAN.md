# Task 924: Sol-H3-VAE decoder on the 4x8 Blackhole mesh (plan, written before the build)

Sources read: official code `sol_h3_vae/model.py` (sha256 7832dae9..., the copy #915 downloaded, revision
6a8a33fc61e0) and its checkpoint header; the model card; today's decoder
`models/tt_dit/models/vae/minimax_h3/`; task 894's decode parts (`tt-project/t894/VAE.md`).

## 1. Layer inventory, mapped to tt_dit layers

Sol-H3-VAE keeps 24 of the H3 decoder's 36 layers (width 2048, 32 heads x 64, 1.618 B parameters, fp32 6.47 GB).

| Sol-H3-VAE part (checkpoint keys) | Count | tt_dit layer | Note |
|---|---|---|---|
| `post_quant_conv` 1x1x1 + `x_embedder` 24->2048 | 1 | `Linear` (`proj_in`) | folded into one matmul, as today |
| `blocks.N.norm1`, `norm2` (RMSNorm, weight only) | 48 | `RMSNorm` | as today |
| `blocks.N.attn.to_qkv` 2048->6144 | 24 | `Linear` | rows regrouped from per-head `[q,k,v]` to `[Q,K,V]`; q/k lanes permuted for the fused RoPE op |
| q/k RMSNorm (no weight) + RoPE (48 of 64 lanes, window-local ids) | 24 | `dit_fused_distributed_rmsnorm` via `MiniMaxH3ViTAttention._norm_rope` | one 1312-row table for all windows and both shifts |
| window attention, 1280 tokens + global keys, masked | 24 | `ttnn.transformer.scaled_dot_product_attention` with `attn_mask` | today's call has no mask; new use |
| `blocks.N.attn.to_out` + `scale1` + residual | 24 | `dit_minimal_matmul_addcmul_fused` (`_proj_add_residual`) | `scale1` folded into the weight |
| `blocks.N.ff.w1` 2048->16384, SwiGLU | 24 | `Linear(activation_fn="swiglu")` | halves swapped: Sol packs `[gate|up]`, tt_dit `[up|gate]` |
| `blocks.N.ff.w2` 8192->2048 + `scale2` + residual | 24 | `_proj_add_residual` | `scale2` folded |
| `register_tokens` (4) + zero class token, one set per 5-latent block | 1 | `Parameter` + `ttnn.embedding` | globals live as one small replicated tensor |
| global attention (each block's 5 globals over all the block's tokens) | 24 | new: `matmul`/`exp`/`sum` per chip + `all_gather` + `sum` over the mesh | no existing layer; see 3 |
| shifted windows (odd layers: 8 tokens in space, 2 latents in time) | 23 moves | new: `ccl_manager.neighbor_pad` + `ttnn.embedding` row gather | no existing layer; see 3 |
| `norm_out` (LayerNorm) + `proj_out` 2048->3072 | 1 | `LayerNorm`, `Linear` | as today; pixel de-normalisation folded as today |
| unpatchify 3x4x16x16, drop first 3 frames of each 5-latent block | 1 | host `unpatchify` | v1 on host; device YUV export is a follow-up |

`MiniMaxH3TransformerBlock` is reused as the container of each layer's weights and op configs. Nothing in today's
decoder is changed.

## 2. Shard layout and per-chip memory fit (10 s, 1344x768: 72 latents, 48x84 tokens, 290,304 tokens)

Layout "time x height": the mesh's 8 columns split time (2 five-latent windows a chip), its 4 rows split height
(one 16-token window row a chip), and each chip holds all 6 width windows. A chip holds 12 windows of 1280
tokens (15,360 tokens) in both the plain and the shifted grid, so a shift moves a token at most to the next
chip up or left: 2 latents in time, 8 tokens in height (the 8 tokens in width stay on the chip).

| Per chip, bf16 | Size |
|---|---|
| weights, 24 layers (today's 36 layers: 4.8 GB) | 3.2 GB |
| tokens x `[12,1280,2048]` | 63 MB |
| tokens + 32 global rows a window `[12,1312,2048]` | 65 MB |
| q,k,v `[12,1312,6144]` | 194 MB |
| MLP up before the gate `[12,1280,16384]` / after | 503 MB / 252 MB |
| attention mask `[12,1,1312,1312]`, two grids | 2 x 41 MB |
| global scores `[12,32,1312,32]` | 32 MB |
| padded box for a shift `[6,12,24,16,2048]` | 113 MB |
| output `[12,1280,3072]` | 94 MB |
| peak beside the weights | about 1 GB |

Fits: about 4.3 GB a chip at the peak; with today's decoder also loaded (for the comparison job) about 9 GB.
Sol-H3-VAE needs whole clips (the card: "it cannot stream latent by latent"), and this layout gives it that
with no tiles and no seams.

## 3. The two new pieces

- Shift between layers: untilize, `neighbor_pad` (2 rows in time from the left chip, 8 rows in height from
  the chip above, or the reverse), then one `embedding` row gather into the new windows. 3 ops, 23 times.
- Global attention: each chip adds a 32-row suffix to every window (the globals of the window's one or two
  5-latent blocks), so one masked attention call serves tokens and globals. The globals' own attention over
  all tokens of a block is put together from the per-window results: each window's softmax sum Z is
  recomputed (`matmul`, `exp`, `sum`), the window results are weighted by Z, summed over the mesh
  (`all_gather` + `sum` on both axes) and divided by the total Z.

## 4. Time expected (estimates, not measured)

Today: 1.29 s (chips 1.20 s, host 0.09 s; task 894). 24 of 36 layers and no overlap between tiles put the
matmul part near 0.55 s. v1 adds per layer a concat, two slices, the shift (3 ops) and about 30 small global ops,
so v1 is expected at 0.9-1.3 s on the chips, plus a host read-back of 3 GB that today's YUV path avoids.
Reaching task 894's 0.4-0.6 s needs follow-ups: a fused shift kernel, a fused global merge, device unpatchify + YUV.

## 5. Tests

- CPU: the mesh algorithm in torch (same tables, same weight mapping) against a dense first-principles
  decoder on small random weights; geometry checks of the tables.
- Device (blx04 broker): at most 5 jobs, at most 45 box-minutes. Job 1: per-layer PCC on a crop
  (42 latents, 16x16 tokens) against the official decoder with the real weights. Job 2: 10 s decode time
  beside today's decoder on the same latents, clips of 2 seeds from both.
