# Performance design

Design of the text-only document-embedding path on one Blackhole p150 (12x10 worker grid; 11x10 is also
supported). Results and how to run the bench are in the [model README](../../README.md#performance).

The forward works on a packed layout `[1, 1, N, hidden]` with `N = B * S_pad` (one padded row per document).
At the bench shapes (N = 16384 rows) every projection is a large, compute-and-DRAM-bound matmul, and the
Gated DeltaNet (GDN) layers and norms are bandwidth-bound passes over `[N, 2048..6144]` activations. The design
goal is to touch DRAM as few times as possible per layer and to keep the cores busy while doing it.

## Precision policy

Set in `tt/config.py` (`PrecisionConfig`), `tt/mlp.py` and `tt/decoder_layer.py`. Each choice stays within the
accuracy bar (per chunk cosine >= 0.99 vs HF fp32, mean >= 0.995).

- Residual stream: bf16 (halves the bytes of every residual read, write and norm).
- Projection weights: bfp8 (MLP gate/up, GDN and attention projections). Projection inputs of the token mixers
  and of the MLP are bfp8 too, which halves the unpack bytes of the matmuls that read them.
- Matmul fidelity: LoFi for the GDN and attention projections and the MLP down projection; HiFi2 for the MLP
  gate/up and for the qkv and z GDN input projections of layers 0 and 2, where LoFi used too much of the budget. FP32 DST
  accumulation everywhere, with packer L1 accumulation for the ttnn projection matmuls.
- MLP hidden activations (after SwiGLU) are bfp8.
- Norm statistics, the GDN recurrence state and the recurrence math are fp32. Norm gamma in the fused add +
  RMSNorm is bf16 for the row-owning matmul's norm prologue (fp32 elsewhere), whose multiplies run at HiFi2.
- Attention: q, k, v and the sigmoid gate in bfp8, SDPA at HiFi2 (LoFi at S_pad <= 1024 on the batched core),
  key-padding mask in bfp4.
- The recurrence output `o` is bf16 and the gated norm runs at HiFi4: HiFi2 pushed the cosine of very short rows
  (a few tokens per document) below the bar.

## Trace

`tt/model.py` captures one metal trace per input signature (batch, padded length, chunk layout) on first use and
replays it afterwards. The per-call device tensors (token ids, cos/sin tables, masks, pooling spans) live in
persistent buffers that `prepare` refills, so a replay is a buffer copy plus one `execute_trace`. This removes
host dispatch time between the programs; the forward is device-bound. `PPLX_TRACE=0` runs the same forward
eagerly, which per-op profiling needs. The trace region size is set in `demo/embedding_model.py`
(`DEVICE_PARAMS`).

## Gated DeltaNet path

Layers 0, 2, ..., 10. Everything between the input projections and the output projection is a `ttnn.generic_op`
(kernels under `tt/gdn/kernels`), so the intermediates stay in L1 or move once through DRAM in a compact format.

- Gates (`tt/gdn/gates.py`): one pass over x computes `beta = sigmoid(x W_b)` and
  `g = -exp(A_log) softplus(x W_a + dt_bias)` in fp32 dest (and the padding mask multiply when a batch has padded
  rows). Replaces the mask multiply, the linear, two slices and the elementwise ops. Sequences folded behind each
  other for the recurrence get a large negative `g` at their first token, which resets the state exactly.
- Conv (`tt/gdn/conv2.py`): the 4-tap causal depthwise convolution, SiLU and the q/k L2 norm (with the q scale
  folded in) in one program. The history resets in-kernel at every sequence start, so packed rows are exact
  whatever the padding holds. q and k are written head-major for the recurrence and v token-major; the qkv
  projection writes bfp8, which halves the bytes of that write-bound projection and of the conv's read. The q/k
  norm is taken from the Gram diagonal to cut pack-thread work.
- Recurrence (`tt/gdn/rec.py`, `tt/gdn/kernels/rec`): the chunked delta rule (chunk 32) as a `generic_op` that
  reuses the geometry, core placement and producer map of ttnn's `chunk_gated_delta_rule` fused program, with
  kernels that consume the pre-normed head-major q/k (the in-kernel q/k norm, a bottleneck of the producer cores, is
  skipped) and write `o` in bf16 head-major.
- Gated norm (`tt/gdn/gated_norm.py`): `rmsnorm(o) * w * silu(z)` per 128-wide value head in one program that
  reads z in place from the fused projection output. One DRAM pass fewer than a norm followed by a multiply; the
  compute is arranged so SFPU work runs on the pack thread and the FPU multiplies reuse dest.
- The end-of-layer add + RMSNorm that feeds the next GDN layer is deferred into the projection matmul that
  consumes it (see Row-owning matmuls), so the normed input is produced without a separate pass.

## Fused qkv + q/k RMSNorm + RoPE

Full-attention layers 1, 3, ..., 11 (`tt/qkv_nr.py`, `tt/qk_norm_rope.py`). The qkv projection is a row-owning
matmul whose epilogue runs the zero-centered RMSNorm and the rotate-half RoPE on each q/k head while it is still in
L1, writes q/k head-major and packs v directly. The qkv tensor never reaches DRAM (it would be written and read
back once per layer: 107 MB at 32x512). The RoPE rotation is a tile swap on the permuted head channels
(`tt/rope.py`). The softmax scale (a power of two) is folded into the q-norm gamma on the batched SDPA core, which
avoids ttnn's per-layer pre-scaling of the whole mask. When the resident rows do not fit L1 the separate
`qk_norm_rope` program is used.

## Fused add + RMSNorm

`tt/fused_norm.py`: `y = a + b`, `n = rmsnorm(y) * gamma` in one program. The add runs on the SFPU from operands
unpacked straight to dest (exact), the sum of squares is fp32, the multiplies run on the FPU, and the output is
rounded to the requested dtype (bfp8 when the consumer is a matmul). It is used at both residual joins of a layer
and carries across layer boundaries: the end-of-layer add of layer `i` is fused with the input norm of layer
`i + 1` (or the final norm).

## Row-owning matmuls

`tt/mm_row.py`, kernels in `tt/kernels/mm_row`. For the tall activations here (16384 rows) each core owns whole
tile rows of x with all of K resident in L1, so no partial sums move between cores. The weight is streamed once
as full-K column panels read by a single sender and multicast to the cores, with a pipelined 2-slot buffer. Each
output tile is accumulated once in dest. The row count is balanced over the grid (4.27 tile rows per core at
16384 rows on 12x10: the busiest core has 5). Epilogues fused into the same program:

- SwiGLU: the weight holds tile-pair interleaved gate/up columns, the output is `silu(gate) * up`, computed on the
  pack thread's SFPU.
- Add + RMSNorm prologue: the residual add and the RMSNorm run before the matmul, on the rows it already holds
  (post-attention norm in front of the SwiGLU matmul; end-of-layer add plus the next input norm in front of the
  GDN projections). Used up to 16384 rows; larger row counts take the separate fused add + norm program.
- Attention gate (`tt/gated_proj.py`): the gate projection with `attn * sigmoid(gate)`, and the output
  projection, so the gate never goes to DRAM and attn is read once.
- Dual projection: the two GDN input projections (qkv and z) share input, dtype and fidelity and run as one
  program with one weight stream.

Matmul block sizes for the remaining ttnn matmuls are explicit (`tt/mm_config.py`) and capped by a CB budget
so they leave room for the L1 residual stream.

## Attention and SDPA path

`tt/attention.py`. At bench lengths (padded rows up to 2048) the core is a single batched
SDPA over `[B, heads, S_pad, D]` with key padding handled by a mask:

- When `S_pad <= 1024` and the batch is padded, key padding rides as one extra tile per head (q column 0 = 1, k
  column 0 = bias) written by the qkv epilogue, and SDPA runs over `D + 32` with no mask tensor. Otherwise a bfp4
  key mask built by a small kernel is used.
- q/k/v enter SDPA in bfp8 (halves the K/V re-reads per Q chunk), q chunk 256, k chunk 128 up to 2048-token rows
  (256 beyond).
- `S_pad` is rounded up to the batched core's alignment (128 up to 512, 256 up to 2048) when the extra rows cost
  less than the windowed fallback does (`spad_for` in `tt/text_model.py`).
- Longer rows (above 8192) use the windowed SDPA or the exact matmul-softmax core from the functional bring-up.

## L1 placement

- The residual stream lives in L1 (interleaved) when one copy fits in about 280 KB per core and the padded length is
  at most 2048. Larger copies would overlap the largest static CB region (matmul CBs are capped to about 1.1 MB for
  the same reason); on an 11x10 grid a 16384-row stream is already too large and stays in DRAM.
- The embedding output (the first residual) is produced in L1 under the same rule.
- Small tables (rope cos/sin rows for positions up to 8192) are gathered from precomputed device tables.
