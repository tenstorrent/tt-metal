# P1a: functional text layers

Functional TTNN implementation of every text-encoder layer kind of
`perplexity-ai/pplx-embed-v2-context-0.6b` (revision `6d1fddab0a18478acc0a51edd1e81333fe441095`),
validated against the HF fp32 CPU model on real weights. One Blackhole P150a (13x10 grid), batch 1
plus a padded batch-2 case, eager (no trace), bfloat16 weights.

Encoder adaptation of the functional-decoder procedure: no KV cache, no paged attention, no decode,
no trace and no perf report in this slice (optimization deferred by the person). Chunked prefill is
not used: the encoder runs the whole sequence in one pass; long-context chunking is the next slice.

## What runs on device

| Module | File | Contract (in -> out) |
|---|---|---|
| Embedding | `tt/embedding.py` | ids uint32 [B, S_pad] -> [1, 1, B*S_pad, 1024] |
| RMSNorm (zero-centered, `1 + w` folded in fp32) | `tt/rms_norm.py` | [..., d] -> [..., d], fp32 accumulate |
| Partial interleaved MRoPE | `tt/rope.py` | positions uint32 [3, N] -> cos, sin [1, 1, N, 64]; device gather from bf16 tables, per-channel axis select |
| Gated full attention | `tt/attention.py` | x bf16 [1, 1, N, 1024] -> fp32; non-causal windowed SDPA |
| Gated DeltaNet | `tt/gated_deltanet.py` | x bf16 [1, 1, N, 1024] -> fp32; fp32 causal conv FIR, `ttnn.transformer.chunk_gated_delta_rule` |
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
source /local/ttuser/gtobar/tt-ops/runs/pplx-embed-v2-context/env.sh
export PPLX_REF_CACHE_DIR=$PPLX_RUN/p1a/ref_cache
pytest models/demos/pplx_embed_v2_context/tests/pcc -q          # 101 tests, ~50 s warm
```

Measured 2026-12-02 with `-s` so the PCC lines are kept: `101 passed, 2 warnings in 31.52s`
(log `$PPLX_RUN/p1a/logs/t_all_r2.log`; an earlier run without `-s` gave `101 passed in 49.62s`,
`t_all_r1.log`). Every number in the table below is copied from the `PCC ...` lines of `t_all_r2.log`.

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

`TT_METAL_WATCHER=10` run of the stack tests at 77, 511 and B2 333/128
(log `$PPLX_RUN/p1a/logs/watcher_run.log`, watcher log under `$PPLX_RUN/p1a/watcher_logs`):
`4 passed, 8 deselected in 38.61s`, same PCC values as without the watcher (77: 0.998308, 511: 0.999692,
B2: 0.999681, determinism max_diff 0), and 0 lines matching `error|assert|exception` in `watcher.log`.

## Precision

Each layer alone is at 0.99999+, but the stack's error grows with sequence length. Measured
attribution (diagnostics under `$PPLX_RUN/p1a/`):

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
   A device matmul ([16,64,128] x [16,128,128], HiFi4, fp32 accumulate; `probe_mm32.py`, log
   `probe_mm32.log`) measured 1.17e-3 relative vs fp64 with fp32 inputs, 2.37e-3 with bf16 inputs,
   3.1e-4 with a bf16 x3 hi/lo split, against 2.0e-7 for torch fp32. So the floor is the matrix engine's
   precision, not a bug in the model code.
3. Matmul activations/weights in fp32 instead of bf16 barely move the stack (8192: 0.998174 base,
   0.998545 fp32 activations, 0.998297 fp32 weights), so they stay bf16.
4. HF-side sensitivity (CPU only, `hf_sensitivity.py 8192`, log `hf_sensitivity_8192.log`): rounding
   the HF fp32 model's weights to bf16 and nothing else gives, at 8192, stack PCC 0.999996 / worst-token
   cosine 0.9977 (embedding only), 0.999949 / 0.929 (all linear weights), 0.999768 / 0.867 (all
   parameters). The model amplifies small perturbations on a few tokens, so the worst-token cosine is a
   much stricter number than PCC.

Replacing one TT mixer inside the otherwise-fp32 HF model (8192, after the SDPA change) gives final
PCC 0.999715 (GDN layer 0), 0.999710 (attention layer 1), 0.999926 (GDN 2), 0.999941 (attention 3),
>= 0.999956 for the rest: early layers dominate, the two error sources are about equal at 8192.

Longer than the brief's range (diagnostic `diag_long_stack.py`, HF references without per-layer
captures):

| L | stack PCC | worst-token cos | p01 token cos | mean-pooled cos | warm eager forward |
|---|---|---|---|---|---|
| 8192 | 0.999105 | 0.668 | 0.984 | | |
| 16384 | 0.998449 | 0.343 | 0.976 | 0.999927 | 1.68 s |
| 32768 | 0.996581 | 0.174 | 0.952 | 0.999891 | 5.33 s |

## Limitations

- Weights bf16, activations into matmuls/SDPA/GDN bf16, residual stream fp32. Embedding table bf16
  (ttnn.embedding requires bf16).
- Stack PCC decreases with length (table above). Extrapolating, it drops below 0.995 somewhere above
  32768 (guess: around 50k-65k) unless the two error sources above are addressed.
- `cu_window_seqlens` holds at most 1024 entries (one uint32 tile): batch <= 511 padded rows per call.
- The conv FIR and the qkvz projection run in fp32 over the whole sequence; DRAM use grows linearly
  (numbers in the forecast below).
- The RoPE table defaults to `max_position_embeddings` (262144) rows; tests use 16384.

## Forecast for the 262144 slice

Expected to break or need change above 8192 (sizes for B = 1, S = 262144):

- DRAM per tensor (P150a has 32 GB): residual fp32 [S, 1024] = 1 GiB; GDN `qkvz` fp32 [S, 8192] = 8 GiB,
  conv FIR fp32 tensors [S, 6144] = 6 GiB each with up to 4 alive (row-major copy, padded copy,
  shifted slice, accumulator) -> about 30 GiB in one GDN call: will not fit. MLP gate/up fp32
  [S, 3584] = 3.5 GiB each. Needs token chunking of GDN (carry `initial_state` / final_state of
  `chunk_gated_delta_rule`, fp32 [16, 128, 128], and the 3-row conv history between chunks) and of the
  MLP / projections (token-wise, any chunk).
- SDPA: one windowed SDPA with S = 262144 and k_chunk 512 means 512 K chunks per query chunk (16 at
  8192), all rescaled through the bf16 accumulator: precision will degrade further (5.4e-3 kernel error
  at 16 chunks); runtime is O(S^2) (32768 already 5.3 s per eager forward for the whole stack).
  Options: an explicit attention with fp32 scores per query chunk (bf16 q/k products, fp32 softmax;
  memory 8 x Qc x S x 4 B = 268 MB for Qc = 32), or an SDPA with fp32 intermediates (tt-metal change).
- GDN: 262144 / 32 = 8192 kernel chunks per call (256 at 8192). Layer-0 head-8 output error measured
  2.1e-3 at position 0, 2.4e-2 at 4096, 4.1e-2 at 8192, 5.0e-2 at 16384 (sub-linear growth). Expect
  head-level error beyond 5e-2 at 262144; chunk 64 halves it (rank-4 path needs device L2 norm first).
- cos/sin tables: 2 x 262144 x 64 x 2 B = 64 MiB, fine. Input upload of position ids [3, S] uint32 =
  3 MiB, fine.
- HF reference (CPU fp32, last_hidden only, `prefill_refs_long.log`): 16384 took 32 s / peak RSS 3.7 GB,
  32768 took 72 s / 5.75 GB. 262144 is 8x longer: between about 10 min (linear part) and about 77 min
  (if the O(S^2) attention dominates); guess, not measured. Per-layer captures are 1 GiB per fp32
  tensor there, so capture only the stack output.
- Stack PCC trend (measured): 0.999105 at 8192, 0.998449 at 16384, 0.996581 at 32768, losing about
  0.0007, then 0.0019 per doubling. Guess: below 0.995 between 50k and 65k tokens and well below it
  at 262144, while the mean-pooled embedding cosine (0.99989 at 32768) degrades much more slowly.
  Fixing it needs the SDPA accumulator and the GDN no-decay-head error addressed, not wider dtypes in
  the model code (item 3 above).
