# GLM-5.3

`zai-org/GLM-5.3` (`glm_moe_dsa`, 78 layers + 1 MTP layer, hidden 6144, 256-expert MoE, MLA + DSA on every
layer). The folder starts from the parts of [`../glm53_flash`](../glm53_flash) that do not depend on Flash's
architecture. It is a scaffold: there is no attention, decoder layer or model yet.

## Layout

Split like `models/experimental/deepseek_v41_flash`: the one-token modules under `tt/decode/`, their multi-token
counterparts under `tt/prefill/` (built on the decode modules, on the same weights), shared pieces at the top of `tt/`,
and `tests/decode/` / `tests/prefill/` mirroring them.

| path | what | from `glm53_flash` |
|---|---|---|
| `tt/decode/decoder_layer.py` | `GLM53DecoderLayer`: `h = x + attn(rms_norm(x))`, `out = h + mlp(rms_norm(h))`, the dense MLP or the MoE | new |
| `tt/decode/attention.py` | `GLM53MLADecode`: MLA + DSA decode step (`mla.qkv_decode`, absorb, indexer + `fused_lightning_select_kv`, `flash_multi_latent_attention_decode`, `W_uv`, `o_proj`), `DecodeStep` position inputs | new |
| `tt/decode/mlp.py` | `GLM53MLP`: TP SwiGLU (dense MLP of layers 0-2, shared expert), weights + decode step | `SwiGLUTP` (decode methods) |
| `tt/decode/moe.py` | `GLM53MoE`: router, expert-sliced routed experts, `FusedExperts` layout, decode step (`fused_experts`) and verify | `MoEEP` (weights + decode methods) |
| `tt/prefill/mlp.py` | `GLM53PrefillMLP(GLM53MLP)`: multi-token `forward` / `partial` | `SwiGLUTP` (prefill methods) |
| `tt/prefill/moe.py` | `GLM53PrefillMoE(GLM53MoE)`: multi-token `forward` (`fused_experts_prefill`, or grouped sparse matmuls) | `MoEEP` (prefill methods) |
| `tt/common.py` | `TPContext`, `WeightLoader`, decode matmul helpers, chunk / decode step state | `pipeline_parallel_prefill/common.py` |
| `tt/weights.py` | `LayerSource`, `ModelSource`: lazy checkpoint access | `pipeline_parallel_prefill/weights.py` (package import of `reference.checkpoint`) |
| `tt/config.py` | `Glm53Config`: flat `glm_moe_dsa` config, indexer `full`/`shared` schedule, MTP layer | new |
| `tt/mlp.py`, `tt/moe.py` | single-device `SwiGLUMLP` / `Router` / `MoE` (one module, `decode=` flag) | as is; clamp skipped at `swiglu_limit = inf` |
| `tt/precision.py`, `tt/sampling.py`, `tt/tokenizer_chat.py` | dtype map, host sampler, tokenizer + chat template | as is (repo id / revision / `$GLM53_HF_MODEL`) |
| `reference/checkpoint.py` | safetensors access, fp8 dequant | `model.layers.*` / `model.embed_tokens` / `model.norm` |

A layer that prefills and then decodes builds `GLM53PrefillMoE` / `GLM53PrefillMLP` (one copy of the weights, both
paths); a decode-only stage can build `GLM53MoE` / `GLM53MLP`.

| test | covers | needs |
|---|---|---|
| `tests/test_config.py` | config parse, indexer schedule vs the weights present, tensor prefixes | host (checkpoint for 3 of 6) |
| `tests/test_sampling.py`, `tests/test_tokenizer_chat.py` | host sampler, tokenizer + chat template vs transformers | host |
| `tests/test_mlp_moe.py` | single-device SwiGLU (unclamped and clamped), router (256 experts), MoE at hidden 6144 | 1 device |
| `tests/decode/test_decoder_layer.py` | `GLM53DecoderLayer` (norms, attention, residuals, dense MLP / MoE) vs HF `GlmMoeDsaDecoderLayer`: real layers 2 (dense) and 3 (MoE, layer 2's selection), real prompt residuals through HF layers 0-3, 4 decode steps on device-written caches; graded on the update `out - x` (PCC and size) vs the exact and the bf4-expert HF layer | 8x4 Galaxy, checkpoint |
| `tests/decode/test_attention.py` | `GLM53MLADecode` vs HF `GlmMoeDsaAttention` (real layers 2 full / 3 shared), T = 200 dense and 2080 sparse; the selected tokens vs HF's top-k | 8x4 Galaxy, checkpoint |
| `tests/decode/test_fused_experts.py` | `GLM53MoE` decode: `fused_experts` vs indexed sparse matmul, traced step time | 8x4 Galaxy, checkpoint |
| `tests/prefill/test_fused_experts_prefill.py` | `GLM53PrefillMoE`: `fused_experts_prefill` vs grouped sparse matmuls, T = 32 .. 2048 | 8x4 Galaxy, checkpoint |

`tests/conftest.py` opens the Galaxy once per session (`galaxy`, `stages`, `stage`) for both folders;
`tests/helpers.py` builds the MoE layer they share.

### Wormhole Galaxy results (2026-12-01, layer 3, one TP4 stage; `tests/prefill` + `tests/decode`)

- `fused_experts_prefill`: **passes** at T = 32 / 128 / 1024 / 2048. Worst-row PCC is ≥ 0.99993 against the sparse
  path. Times: 1.7 / 11.8 / 29.8 / 58.9 ms, against 5.6 / 61.8 / 537 / 1094 ms for the sparse path.
- `fused_experts` (decode): **passes** after the op change below. PCC against the sparse path is ≥ 0.999987 on 16
  tokens. The traced MoE step (router, shared expert and all-reduce included) takes 674 µs, against 1072 µs for the
  sparse path.
  - Before the change it failed with `TT_FATAL: expected at least 12x8 compute grid, got 8x9`. The serial path gave
    each core one 64-column slice of H in 8 rows, so it needed `H / 64 / 8` columns: 12 at H = 6144.
  - The op now gives each core S adjacent slices when the one-slice grid is too wide. That is S = 2 at
    H = 6144, on a 6x8 grid (`fused_experts_serial_shards_per_core` in `fused_experts_device_operation.hpp`). The
    reader fetches the S shards back to back, compute runs one 2S-tile down block, and the writer writes
    2S tiles. The DRAM weight layout is unchanged, so `fused_experts_prefill` and the Python packing are untouched.
  - S = 1 whenever the old grid fits: the Flash H = 4096 test still passes, with its decode step unchanged at
    468 µs. S > 1 is limited to the fp32 `matmul_tiles` path without a fused all-reduce (Wormhole decode).

## Not copied (Flash-only)

KDA (`kda*`, `kda_block/`), mHC (`hyperconnection`, `mhc_*`, `*_mhc`), the NoPE MLA and k-pooled indexer
(`mla.py`, `indexer.py`, Flash's `pipeline_parallel_prefill/mla.py`, `dsa_shard`, `tp_dsa*`), the decoder layers / models /
spec decode built on them, the megakernel stack (`pmk_*`, `mk_*`, `stack_model`, `prefill_tp`, …) and vision.

### Decode attention (2026-12-01, one TP4 stage)

`GLM53MLADecode` matches HF `GlmMoeDsaAttention` on real weights. At T = 200 the PCC is 0.99992-0.99993; at T = 2080
it is 0.99981-0.99999, and 100% of the 2048 selected tokens are HF's top-k for both the full and the shared layer.
Traced, at 4096 cached tokens, a full layer takes 1128 us: qkv_decode 245, indexer 278, select + tilize 155, and
~450 for the absorb, attention, W_uv, o_proj and all-reduce. A shared layer (no indexer) takes ~850 us. A shared
layer currently re-scores with its source layer's indexer, because the select op returns rows, not indices.

## Still to build for GLM-5.3

1. MLA with decoupled RoPE (`qk_rope_head_dim = 64`, interleaved, theta 8e6): prefill and decode, paged latent + rope cache.
2. DSA indexer without key pooling, with RoPE, run on `full` layers and reused on `shared` ones.
3. Decoder layer with a plain residual; 78-layer pipeline; MTP layer (`eh_proj`, `enorm`, `hnorm`, `shared_head`).
4. A CPU reference (`models/demos/deepseek_v3_d_p/reference/glm_5_3/` has block / MoE / MTP references).
