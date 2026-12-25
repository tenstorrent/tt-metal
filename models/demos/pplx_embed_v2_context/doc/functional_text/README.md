# Functional text layers

Functional TTNN implementation of every text-encoder layer kind of
`perplexity-ai/pplx-embed-v2-context-0.6b` (revision `6d1fddab0a18478acc0a51edd1e81333fe441095`),
validated against the HF fp32 CPU model on real weights. One Blackhole P150a, batch 1
plus a padded batch-2 case, eager (no trace), bfloat16 weights.

This is an encoder: no KV cache, no paged attention, no decode. This report describes the eager
functional implementation; the traced, optimized path is in [doc/perf](../perf/README.md). One forward covers
the whole sequence; with the long-context changes the GDN recurrence and the MLP run in token chunks inside it (exact),
and attention runs per query block, so sequences up to the advertised 262144 tokens fit.

## What runs on device

| Module | File | Contract (in -> out) |
|---|---|---|
| Embedding | `tt/embedding.py` | ids uint32 [B, S_pad] -> [1, 1, B*S_pad, 1024] |
| RMSNorm (zero-centered, `1 + w` folded in fp32) | `tt/rms_norm.py` | [..., d] -> [..., d], fp32 accumulate |
| Partial interleaved MRoPE | `tt/rope.py` | positions uint32 [3, N] -> cos, sin [1, 1, N, 64]; device gather from bf16 tables, per-channel axis select |
| Gated full attention | `tt/attention.py` | x bf16 [1, 1, N, 1024] -> fp32; non-causal; matmul attention with fp32 scores and fp32 normalization per query block (default, see "Long context") or windowed SDPA |
| Gated DeltaNet | `tt/gated_deltanet.py` | x bf16 [1, 1, N, 1024] -> fp32; fp32 causal conv FIR, `ttnn.transformer.chunk_gated_delta_rule` (chunk 64, see "Long context"), token chunks with state + conv-history carry |
| Long-context helpers | `tt/chunking.py` | `map_row_blocks` (MLP row blocks), `concat_many` |
| MLP | `tt/mlp.py` | bf16 -> fp32 |
| Decoder layer (both kinds) | `tt/decoder_layer.py` | residual fp32 -> fp32 |
| Text stack | `tt/text_model.py` | `prepare_inputs` (host) -> `forward` (device) -> `to_torch` (host) |

Packed layout: all modules see `[1, 1, N, hidden]` with `N = B * S_pad`, `S_pad = round_up(L, 32)`,
row `b*S_pad + t` = token t of sequence b.

Padding semantics (match HF):
- Full attention: one windowed SDPA over the packed sequence with
  `cu_window_seqlens = [0, L_0, S_pad, S_pad + L_1, 2 S_pad, ...]` (block diagonal). A valid token
  attends exactly to the valid tokens of its own row (HF's bidirectional mask with key padding);
  padded rows only see padded rows. No dense [S, S] mask exists.
- Gated DeltaNet: HF `apply_mask_to_padding_states` (zero padded inputs when batch > 1 and some row
  is padded) is applied with a device token mask. Conv and recurrence are causal and padding is on the
  right, so padding never reaches a valid token.
- PCC is computed on valid tokens only.

## Commands

```bash
source <env>   # tt-metal python_env, TT_METAL_HOME, PYTHONPATH
pytest models/demos/pplx_embed_v2_context/tests/pcc -q          # 105 pass + 5 opt-in skips, ~2.5 min warm
PPLX_LONG_CONTEXT=1 pytest models/demos/pplx_embed_v2_context/tests/pcc/test_text_model_long.py -q -s
```

HF references are cached under `PPLX_REF_CACHE_DIR`, default `<checkout>/../tt-cache/pplx_embed_v2_context/reference`
(outside the repository), keyed by the HF revision, the transformers / torch versions and a hash of the
reference-generation code (`reference_code_hash()`).

The sections before "Long context" describe the first functional version (SDPA attention, GDN chunk 32);
"Long context" (at the end) changed the defaults and re-measured the stack table.

Measured 2026-12-02 (`-s` keeps the `PCC ...` lines, from which the table below is copied).

## PCC vs HF fp32 (real weights, bar 0.995)

Inputs: real text tokens (model card + tech reports corpus); per-layer tests feed HF's own input
for that module. B2 = batch 2 with real lengths 333 and 128 (right padded).

| Test | 1 | 32 | 77 | 128 | 511 | 1000 | 2048 | 8192 | B2 333/128 |
|---|---|---|---|---|---|---|---|---|---|
| rmsnorm layer0 input_layernorm | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | |
| rmsnorm final norm | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | |
| rope cos / sin (text positions) | 1.000000 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | |
| mlp layer0 | 0.999994 | 0.999996 | 0.999995 | 0.999995 | 0.999995 | 0.999995 | 0.999995 | 0.999996 | |
| mlp layer1 | 0.999997 | 0.999995 | 0.999994 | 0.999993 | 0.999993 | 0.999992 | 0.999992 | 0.999993 | |
| full attention layer1 | 0.999996 | 0.999994 | 0.999994 | 0.999994 | 0.999994 | 0.999993 | 0.999993 | 0.999990 | 0.999994 |
| gated deltanet layer0 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999999 | 0.999998 | 0.999999 |
| decoder layer0 (GDN) | 0.999980 | 0.999996 | 0.999997 | 0.999997 | 0.999997 | 0.999997 | 0.999997 | 0.999995 | 0.999997 |
| decoder layer1 (attention) | 0.999995 | 0.999997 | 0.999997 | 0.999997 | 0.999997 | 0.999997 | 0.999996 | 0.999993 | 0.999997 |
| **12-layer stack + final norm** | 0.999965 | 0.999671 | 0.998308 | 0.999318 | 0.999692 | 0.999767 | 0.999577 | **0.999105** | 0.999681 |

Other measured rows:
- rope with distinct 3-axis positions (vision-like, B=2, L=300) vs HF `rotary_emb`: cos 0.999999,
  sin 0.999999, max abs 1.95e-3 (bf16 table rounding); `apply_rotary` vs HF `apply_rotary_pos_emb`:
  0.999998 at 77 and 2048.
- decoder layers 2..11 at 511 tokens: 0.999997 to 0.999999. Layer-contribution PCC
  (output - input vs HF) at every tested length and layer: >= 0.999963.
- Stack per-token cosine (worst token) at 8192: 0.668; 1st percentile 0.984; mean-pooled hidden
  cosine is 0.9999+ (see "Precision" below).

## Determinism

`test_text_model_determinism`: same input twice -> bit-identical stack output (`torch.equal`, max
diff 0.0) at 2048 and at B2 333/128. Also bit-identical at 16384 and 32768 (diagnostic, below).

## Fallback audit

1. Runtime: `test_text_model_fallback_audit` runs `TextModel.forward` under a
   `torch.overrides.TorchFunctionMode` recorder and with `ttnn.from_torch`, `ttnn.to_torch`,
   `ttnn.as_tensor`, `ttnn.Tensor.cpu`, `ttnn.Tensor.to_torch` wrapped by counters. Result: 0 torch
   calls, 0 host conversions inside the forward (B2 333/128, all 12 layers, final norm, RoPE gather).
2. Static: an AST scan of `tt/*.py` lists every function that mentions `torch.`, `from_torch`,
   `to_torch`, `.cpu(` or `as_tensor`: only constructors (`from_state_dict`, `from_weight`,
   `from_config`), table builders in `rope.py`, and the host boundary helpers in `text_model.py`
   (`build_text_inputs`, `prepare_inputs`, `to_torch`, `pack_hidden`, `unpack_hidden`). No `forward`,
   `mix`, `causal_conv_silu`, `apply_rotary` or `_gather` appears.
3. Constants (`-exp(A_log)`, conv taps, norm `1 + w`, q/gate row split, RoPE tables) are computed once
   at setup.

## Watcher

`TT_METAL_WATCHER=10` run of the stack tests at 77, 511 and B2 333/128:
`4 passed, 8 deselected in 38.61s`, same PCC values as without the watcher (77: 0.998308, 511: 0.999692,
B2: 0.999681, determinism max_diff 0), and 0 lines matching `error|assert|exception` in `watcher.log`.

## Precision

Each layer alone is at 0.99999+, but the stack's error grows with sequence length. Measured
attribution:

1. **SDPA accumulates in bf16 across K chunks.** `sdpa_program_factory.cpp` keeps the running output
   and softmax statistics in Float16_b. Kernel-only error on layer 1 at 8192 (vs exact attention on the
   same bf16 q/k/v): q128/k128 1.21e-2 relative, q64/k64 1.76e-2, q128/k256 8.0e-3, q32/k512 5.4e-3
   (bigger chunks do not fit L1 at head_dim 256). Switching the default to q32/k512 raised the 8192
   stack PCC from 0.998174 to 0.999105.
2. **chunk_gated_delta_rule error grows with position for heads that barely decay.** On layer 0 at
   8192 (vs fp32 torch on the same bf16 inputs) the kernel output error is 2.9e-3 relative over tokens
   0-512 and 3.9e-2 over 7680-8192; with a constant g = -0.05 (fast decay) it stays flat at 2.0e-3, with
   g = 0 it grows like the real input (4.1e-2 at the end). Head 8 of layer 0 (mean per-token decay 1.0)
   carries most of it (6.1e-2 vs <= 9.4e-3 for the other heads at 32768). The op runs fp32 CBs at HiFi4 already; all variants
   (fused, phased, HORNER, FORWARD_SUBSTITUTION) give the same error, chunk 64 (rank-4 path) halves it.
   A device matmul ([16,64,128] x [16,128,128], HiFi4, fp32 accumulate)
   measured 1.17e-3 relative vs fp64 with fp32 inputs, 2.37e-3 with bf16 inputs,
   3.1e-4 with a bf16 x3 hi/lo split, against 2.0e-7 for torch fp32. So the floor is the matrix engine's
   precision, not a bug in the model code.
3. Matmul activations/weights in fp32 instead of bf16 barely move the stack (8192: 0.998174 base,
   0.998545 fp32 activations, 0.998297 fp32 weights), so they stay bf16.
4. HF-side sensitivity (CPU only): rounding
   the HF fp32 model's weights to bf16 and nothing else gives, at 8192, stack PCC 0.999996 / worst-token
   cosine 0.9977 (embedding only), 0.999949 / 0.929 (all linear weights), 0.999768 / 0.867 (all
   parameters). The model amplifies small perturbations on a few tokens, so the worst-token cosine is a
   much stricter number than PCC.

Replacing one TT mixer inside the otherwise-fp32 HF model (8192, after the SDPA change) gives final
PCC 0.999715 (GDN layer 0), 0.999710 (attention layer 1), 0.999926 (GDN 2), 0.999941 (attention 3),
>= 0.999956 for the rest: early layers dominate, the two error sources are about equal at 8192.

Longer sequences (HF references without per-layer captures):

| L | stack PCC | worst-token cos | p01 token cos | mean-pooled cos | warm eager forward |
|---|---|---|---|---|---|
| 8192 | 0.999105 | 0.668 | 0.984 | | |
| 16384 | 0.998449 | 0.343 | 0.976 | 0.999927 | 1.68 s |
| 32768 | 0.996581 | 0.174 | 0.952 | 0.999891 | 5.33 s |

## Limitations

- Weights bf16, activations into matmuls/SDPA/GDN bf16, residual stream fp32. Embedding table bf16
  (ttnn.embedding requires bf16).
- Stack PCC decreases with length (table above; longer lengths under "Long context").
- `cu_window_seqlens` holds at most 1024 entries (one uint32 tile): batch <= 511 padded rows per call.
- The conv FIR and the qkvz projection run in fp32; DRAM use grows linearly with the length run in one step.
- The RoPE table defaults to `max_position_embeddings` (262144) rows; tests use 16384.

## Long context (to 262144)

### What changed

- **Token chunking, exact.** `TextInputs.token_chunk` (default `PrecisionConfig.token_chunk = 16384`):
  the GDN runs the sequence in steps carrying the recurrent state (fp32 [B, 16, 128, 128]) and the
  last 3 conv inputs; the post-attention norm + MLP + residual add runs in row blocks. Chunked output is
  bit-identical to unchunked (`test_text_model_chunked_equals_unchunked`: 8192 with chunk 2048 and B2
  333/128 with chunk 128, max diff 0.0; also 8192 with 4096 and 6144).
- **GDN kernel chunk 64** (`gdn_chunk`): rank-4 q/k/v with q/k L2-normalized by `ttnn.rms_norm`
  (`rms_norm(x, eps/d) / sqrt(d)` = HF `l2norm`). Halves the kernel error that grows with position on
  heads with decay ~1 (layer 4 at 8192, vs fp32 torch on the same bf16 inputs: rel 1.88e-2 at chunk
  32, 1.04e-2 at chunk 64; the recurrent kernel `fused_recurrent_gated_delta_rule` 2.28e-1).
- **Matmul attention** (`attention_impl = "matmul"`): per query block, fp32 scores (bf16 q k^T with
  fp32 output), key-padding bias, `exp(s - rowmax)` fused in one subtract, one fp32-accumulating
  matmul against `[v | 1]` for numerator and denominator. Replaces SDPA (bf16 running statistics,
  rel 1.26e-1 vs exact at 262144 keys) and avoids `ttnn.softmax` (row sums off by up to 3e-2 at
  262144-wide rows). Query block sized so one fp32 score block is <= 2 GiB.
- The GDN kernel's constant tiles are built once at setup (before: uploaded from the host by the op
  on every call). The HF reference cache is outside the repository; its key includes a code hash.

### Results (real weights, batch 1, HF fp32 last_hidden_state, measured 2026-12-02)

Gates: stack PCC >= 0.995 and min over 64-token windows of cosine(mean-pooled TT, mean-pooled HF)
>= 0.99. Per-token cosine is informational. TT time = one eager forward incl. first-run compile for
that length (`test_text_model_long`; the lengths up to 8192 are from the default test run). Peak DRAM = allocated DRAM sampled at every `ttnn.deallocate` during the forward
(measured; a lower bound, op-internal temporaries are not sampled), of 31.83 GiB; 1.19 GiB of it is
weights.

| L | stack PCC | min 64-window cos | token cos p50 / p1 / min | TT forward | HF fp32 CPU | peak DRAM |
|---|---|---|---|---|---|---|
| 1 | 0.999939 | 0.999939 | 0.99994 / 0.9999 / 0.9999 | | | |
| 32 | 0.999585 | 0.999968 | 0.99998 / 0.9988 / 0.9985 | | | |
| 77 | 0.998254 | 0.999903 | 0.99997 / 0.9844 / 0.9583 | | | |
| 128 | 0.998808 | 0.999925 | 0.99996 / 0.9935 / 0.9796 | | | |
| 511 | 0.999664 | 0.999955 | 0.99997 / 0.9939 / 0.9671 | | | |
| 1000 | 0.999751 | 0.999918 | 0.99997 / 0.9958 / 0.9787 | | | |
| 2048 | 0.999675 | 0.999925 | 0.99997 / 0.9935 / 0.7921 | | | |
| 8192 | 0.999566 | 0.999877 | 0.99995 / 0.9926 / 0.8211 | | | |
| B2 333/128 | 0.999758 | 0.999970 | row 0: 0.99997 / 0.9963 / 0.9664 | | | |
| 16384 | 0.999445 | 0.999647 | 0.99994 / 0.9916 / 0.6957 | 6.0 s | 26.5 s | 5.64 GiB |
| 32768 | 0.999095 | 0.999042 | 0.99992 / 0.9865 / 0.2524 | 5.9 s | 67.5 s | 5.98 GiB |
| 65536 | 0.997854 | 0.998038 | 0.99984 / 0.9841 / 0.5795 | 22.2 s | 209.9 s | 6.65 GiB |
| 100003 | 0.997466 | 0.995754 | 0.99980 / 0.9844 / 0.5639 | 62.2 s | 428.1 s | 7.19 GiB |
| 131072 | 0.996881 | 0.993952 | 0.99977 / 0.9834 / 0.1171 | 94.3 s | 787.4 s | 8.01 GiB |
| 262144 | 0.996447 | **0.987368 (FAIL)** | 0.99976 / 0.9735 / 0.1162 | 374.0 s | 2740.5 s | 10.69 GiB |

262144 row: `PPLX_LONG_CONTEXT=1 pytest -q -s -p no:cacheprovider tests/pcc/test_text_model_long.py -k 262144`: fails only the window gate, on 1 of 4096 windows (tokens
246912-246975; 3 windows are below 0.995). Supported to the window gate: 131072. See "What limits
precision now".

Determinism: bit-identical repeat at 65536 (`test_text_model_long_determinism`), 2048 and B2.
Fallback audit (runtime recorder, now on the chunked path: B2 333/128 with token_chunk 128, so the GDN
chunk loop, MLP row blocks and the per-row matmul attention with key bias all run): 0 torch calls,
0 host conversions. The AST scan of `tt/*.py` lists only setup / boundary functions (`from_state_dict`,
`from_weight`, `from_config`, `load_device_weights`, `gdn_const_tiles`, rope table builders,
`build_text_inputs`, `prepare_inputs`, `to_torch`, `pack_hidden`, `unpack_hidden`, `valid_lengths`).

The worst window at 131072 (cos 0.99395, tokens 94848-94911) is inside a markdown table of
`| | | |` cells: the remaining error is content dependent (repetitive tokens), not only positional;
the per-eighth window minimum there is 0.9985 0.9984 0.9979 0.9988 0.9987 0.9940 0.9971 0.9984.

### Long tests

`tests/pcc/test_text_model_long.py`: 16384 and 32768 run by default; `PPLX_LONG_CONTEXT=1` adds
65536, 100003, 131072, 262144 and the 65536 determinism check. Runtime of the opt-in set: about 4 min
of TT work up to 131072 plus about 6.5 min for 262144 (TT forwards above), plus the HF references on
the first run (cached afterwards; 46 min at 262144, host max RSS 32.7 GB). The long test raises the
repo's 300 s pytest timeout to 4 h. 262144 currently fails (window gate, see below).

### What limits precision now

Per-layer check at 32768 with the defaults above: isolated
attention layers' contribution error is 2e-3 to 6e-3 and flat in position; isolated GDN layer 4 still
grows from 8.0e-3 (positions 0-4k) to 2.9e-2 (28-32k), the other GDN layers from 5e-3 to 1.2e-2 at
most. The GDN growth is inside `chunk_gated_delta_rule` (vs fp32 torch on the same bf16 inputs, layer 4
at 8192: 3.2e-3 at the start, 1.7e-2 at the end with chunk 64; the six heads of layer 4 with mean decay
>= 0.999 dominate). Chunk 64 is the largest the op accepts, and the per-token recurrent kernel is 10x
worse, so further gains need a kernel change. fp32 activations into all matmuls
moved 131072 only from 0.996881 / 0.993952 to 0.997175 / 0.994007 (rejected). At 262144, fp32
projection weights (0.996346 / 0.987873) and fp32 attention q/k/v with fp32 RoPE (0.996595 / 0.985095)
leave the same worst window within +-0.003 (rejected). The op accepts only bf16 q/k/v, so the 262144
window gate is blocked on higher-precision accumulation inside `chunk_gated_delta_rule` (kernel change,
outside this model directory).
