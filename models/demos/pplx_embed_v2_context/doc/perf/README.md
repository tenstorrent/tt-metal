# Performance design

Design of the text-only document-embedding path on one Blackhole p150 (12x10 worker grid; 11x10 is also
supported). Results and how to run the bench are in the [model README](../../README.md#performance).

The forward works on a packed layout `[1, 1, N, hidden]` with `N = B * S_pad` (one padded row per document).
At the bench shapes (N = 16384 rows) every projection is a large, compute-and-DRAM-bound matmul, and the
Gated DeltaNet (GDN) layers and norms are bandwidth-bound passes over `[N, 2048..6144]` activations. The design
goal is to touch DRAM as few times as possible per layer and to keep the cores busy while doing it.

## Precision policy

Set in `tt/config.py` (`PrecisionConfig`), `tt/mlp.py` and `tt/decoder_layer.py`. Each choice stays within the
accuracy bar (per chunk cosine >= 0.99 vs HF fp32, mean >= 0.995). These are the fast policy; short spans use the
precise one described at the end of this section.

- Residual stream: bf16 (halves the bytes of every residual read, write and norm).
- Projection weights: bfp8 (MLP gate/up, GDN and attention projections). Projection inputs of the token mixers
  and of the MLP are bfp8 too, which halves the unpack bytes of the matmuls that read them.
- Matmul fidelity: LoFi for the GDN and attention projections (the GDN output projection included) and the MLP down
  projection; HiFi2 for the MLP gate/up. FP32 DST accumulation everywhere, with packer L1 accumulation for the ttnn
  projection matmuls.
- MLP hidden activations (after SwiGLU) are bfp8.
- Layer 11's MLP down projection also keeps a bf16 copy of its weight. Its output column 0 carries the massive
  activation, and bfp8 shares one exponent per 16 output channels, so channels 1-15 lose a few percent of weight
  precision, which decides the worst short chunks. A batch with a chunk span shorter than 64 tokens runs that layer's
  down projection with the bf16 copy (the choice is part of the trace key); long-span batches, e.g. single-chunk
  512-token rows, keep bfp8.
- Norm statistics, the GDN recurrence state and the recurrence math are fp32. Norm gamma in the fused add +
  RMSNorm is bf16 for the row-owning matmul's norm prologue (fp32 elsewhere), whose multiplies run at HiFi2.
- Attention: q, k, v and the sigmoid gate in bfp8, SDPA at HiFi2 (LoFi at S_pad <= 1024 on the batched core, except
  in batches with a chunk span shorter than 64 tokens), key-padding mask in bfp4.
- GDN intermediates: the conv writes q, k and v in bfp8 when the recurrence runs through the generic_op port, `o` is
  bfp8, and the gated norm writes bfp8 (its input to the output projection). The gates and the gated norm run at
  HiFi2; the recurrence prep and scan run at HiFi3, and at HiFi2 for rows of at most 2048 tokens (each row's state
  is separate, so a row's recurrence is as long as its padded length). The prep hands the strictly lower triangle to
  the SFPU forward-substitution solve in bf16 (fp32 solve, one load per element).
- Short spans: pooling over a span of a few tokens exposes the per-token error that long spans average away, and some
  tokens are ill-conditioned (a small error anywhere flips their final state), so on them every cut above adds up.
  Spans of 17 tokens or more hold a cosine of at least 0.9956 on the fast policy; a multi-chunk document set with
  chunks of 1-5 tokens fell to 0.953. Rows with short spans therefore run on a precise twin of the model
  (`tt/precise.py`): the same code imported a second time with the precise environment (`precise_env`), which gives an
  fp32 residual, bf16 weights and activations, HiFi4 everywhere, fp32 gate/up accumulation, exact-softmax matmul
  attention (all rows of the batch in one batched matmul per query block) with unfused projections, the GDN through `chunk_gated_delta_rule` with a separate conv, and unfused add +
  RMSNorm. On that set the cosine rises to 0.998. The twin is built on first use and shares nothing with the fast
  model's modules.
- Routing is per row and uses span and row lengths only (documents: the chunk token spans; queries: the whole row). A
  row takes the twin if it has a valid span shorter than 9 tokens (any row length: spans of 1-8 tokens fail often and
  badly on the fast path in long rows), or a valid span shorter than 32 tokens in a row of fewer than 64 valid
  tokens. Chunks of 9-16 tokens in longer rows stay on the fast path. Routing per row rather than per batch keeps
  ordinary document batches that merely have one short final chunk on the fast path.
- Mixed batches: the rows are split into a fast sub-batch and a twin sub-batch (`SplitInputs` in `tt/model.py`), each
  trimmed to its own longest row, and the two outputs are concatenated on device. Fast rows, twin rows and the concat
  are captured in one trace per input signature. The route (plain, split or all-twin) is part of the trace's shape
  key: capturing a split or twin trace releases the plain fast traces, and the reverse, because the twin allocates
  persistent tensors (weights, per-shape constants) in the eager first call of a signature and one allocated after a
  capture could land in a trace's freed intermediates. With traces off the twin runs eagerly. Twin rows are several
  times slower per token than fast rows, so only rows that need the precision take them.

## Trace

`tt/model.py` captures one metal trace per input signature (batch, padded length, chunk layout; host-side tensors such
as the chunk mask by content) on first use and replays it afterwards. The per-call device tensors (token ids, cos/sin tables, masks, pooling spans) live in
persistent buffers that `prepare` refills, so a replay is a buffer copy plus one `execute_trace`. This removes
host dispatch time between the programs; the forward is device-bound. `PPLX_TRACE=0` runs the same forward
eagerly, which per-op profiling needs. The trace region size is set in `demo/embedding_model.py`
(`DEVICE_PARAMS`).

## Gated DeltaNet path

Layers 0, 2, ..., 10. Everything between the input projections and the output projection is a `ttnn.generic_op`
(kernels under `tt/gdn/kernels`), so the intermediates stay in L1 or move once through DRAM in a compact format.

- Gates (`tt/gdn/gates.py`): one pass over x computes `beta = sigmoid(x W_b)` and
  `g = -exp(A_log) softplus(x W_a + dt_bias)` in fp32 dest (and the padding mask multiply when a batch has padded
  rows). Replaces the mask multiply, the linear, two slices and the elementwise ops. When the recurrence port runs,
  the receivers zero the state at every folded-in row start (see Recurrence), so the gates add nothing there;
  otherwise sequences folded behind each other get a large negative `g` at their first token, which scales the
  previous state by about 2e-9. Core i reads the weight pages starting at page i % Kt and its own replica of the
  constant tiles, so the cores do not convoy on one DRAM bank at kernel start.
- Conv (`tt/gdn/conv2.py`): the 4-tap causal depthwise convolution, SiLU and the q/k L2 norm (with the q scale
  folded in) in one program. The history resets in-kernel at every sequence start, so packed rows are exact
  whatever the padding holds. q and k are written head-major for the recurrence and v token-major, in bfp8 when the
  recurrence port consumes them (it reads the CB format, which halves the conv's write and the port's read); the
  qkv projection writes bfp8 too, which halves the bytes of that write-bound projection and of the conv's read. The
  q/k norm is taken from the Gram diagonal to cut pack-thread work, with the rsqrt only on the two diagonal faces.
  The SiLU on the pack thread is the bf16-grade `calculate_silu<false>` issued as raw SFPU instructions for two rows
  at a time (`tt/gdn/kernels/conv2_silut.hpp`): the same operations on the same values, with each row's dependent
  multiply-add filling the other row's latency slot.
- Recurrence (`tt/gdn/rec.py`, `tt/gdn/kernels/rec`): the chunked delta rule (chunk 32) as a `generic_op` that
  reuses the geometry, core placement and producer map of ttnn's `chunk_gated_delta_rule` fused program, with
  kernels that consume the pre-normed head-major q/k (the in-kernel q/k norm, a bottleneck of the producer cores, is
  skipped) and write `o` in bfp8 head-major. For folded rows the receivers replace the state entering every chunk
  that starts a row by exact zeros, so a folded row is computed exactly like an unfolded one whatever the previous
  row, padding included, held. The zero initial state is formed by the scan compute itself, with no zeros program per
  layer and no state read.
- Gated norm (`tt/gdn/gated_norm.py`): `rmsnorm(o) * w * silu(z)` per 128-wide value head in one program that
  reads z in place from the fused projection output. One DRAM pass fewer than a norm followed by a multiply; the FPU
  multiplies reuse dest, and the SiLU (which bounds the program) uses the conv's two-row instruction sequence. The
  weight and the 1/V tile are held in 16 copies and core i reads copy i % 16.
- Output projection (K = 2048, N = 1024): the narrow-N matmul (see Narrow-N matmul).
- The end-of-layer add + RMSNorm that feeds the next GDN layer is deferred into the projection matmul that
  consumes it (see Row-owning matmuls), so the normed input is produced without a separate pass.

## Fused qkv + q/k RMSNorm + RoPE

Full-attention layers 1, 3, ..., 11 (`tt/qkv_nr.py`, `tt/qk_norm_rope.py`). The qkv projection is a row-owning
matmul whose epilogue runs the zero-centered RMSNorm and the rotate-half RoPE on each q/k head while it is still in
L1, writes q/k head-major and packs v directly. The qkv tensor never reaches DRAM (it would be written and read
back once per layer: 107 MB at 32x512). On the weight sender the writer kernel (NOC1) reads the weight panels from
DRAM into a 3-panel weight buffer while the reader multicasts on NOC0, and every receiver credits panel p + 1 before
it waits for panel p, so the sender never waits a round trip between panels. The RoPE rotation is a tile swap on the
permuted head channels (`tt/rope.py`). The softmax scale (a power of two) is folded into the q-norm gamma on the
batched SDPA core, which avoids ttnn's per-layer pre-scaling of the whole mask.

That 1D program is kept for the bias-channel route. Everywhere else a 2D program (`qkv_norm_rope_2d`) runs: grid
column c computes head c (8 q heads, k, v: 12 columns) and grid row r a block of tile rows. Each column's top core
reads the head's weight column once and multicasts it down the column, where it stays resident; each row's first core
reads the x rows and their cos / sin and multicasts them along the row. No core streams the whole 3.3 MB weight, and
since no rows are resident it also covers 32768+ rows (1024x32, 2048x16, 2048x32), which before ran the projection
and `qk_norm_rope` as two programs. The epilogue has the same op order as the 1D one. The separate `qk_norm_rope`
program remains for rows above 8192 tokens.

## Fused add + RMSNorm

`tt/fused_norm.py`: `y = a + b`, `n = rmsnorm(y) * gamma` in one program. The add runs on the SFPU from operands
unpacked straight to dest (exact), the sum of squares is fp32, the multiplies run on the FPU, and the output is
rounded to the requested dtype (bfp8 when the consumer is a matmul). It is used at both residual joins of a layer
and carries across layer boundaries: the end-of-layer add of layer `i` is fused with the input norm of layer
`i + 1` (or the final norm).

Rows are split over the grid with the cores that get one more row last in row order, so the extra rows start while the
first rows of the other cores are still finishing their DRAM-bound first read. Each core loads its own row-major gamma
replica (one page per core) in the writer kernel, which is idle until the first y tiles, and replicates it in L1.

When the rows are also split over cores (`tt/fused_norm.py` `SPLIT_SUM`, kernels `*_halves.cpp`), every tile is packed once
per result: the core-local operand and sum are unpacked and packed in place, the squares of a row are summed in one
register tile and reduced once, gamma is one bf16 row that the unpacker broadcasts, and the two data-movement kernels
each read half of the other operand over their own NoC. Only two blocks of four tiles are in flight per NoC, because more
congest it at four images. `tests/perf/add_norm_probe.py` measures the op, `tests/perf/text_core_map.py` shows when each
core of every text op finishes, and `tests/perf/call_clock.py` gives time and clock of whole calls.

At small row counts (at most 8192 rows) the residual between the add + norm programs is core-local: each core's
rows, in the row assignment of the op, live in the core's own L1 slice of an L1-interleaved buffer (`local_tensor`),
so the op reads and writes them without crossing the NoC mesh. Only the fused add + norm chain touches such a tensor;
`text_model.forward` enables it per forward when every layer takes that chain, and any other consumer raises. The
normed output n goes to L1 when its per-core share is at most 40 KB (80 KB for the post-mixer norm and the input norm
of a GDN layer).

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
  projection, so the gate never goes to DRAM and attn is read once. Three cores alternate as weight senders with the
  credit protocol of the fused qkv program (each sender prefetches its next panel during the multicast of the current
  one, in a 4-panel weight buffer when that fits). Used from 2 tile rows per core.
- Dual projection: the two GDN input projections (qkv and z) share input, dtype and fidelity and run as one
  program with one weight stream.

## Column-group matmul

`tt/mm_col.py`, kernels in `tt/kernels/mm_col`. At up to about 4.5k rows (B8 at 512 tokens) one weight stream for the
whole grid leaves the K = 1024 projections far from the FPU peak. This 2D variant splits the work both ways: core
(cx, cy) owns the tile rows of grid row cy (all of K resident, each row read once and multicast along the grid row)
and the weight panels of grid column cx (read once by the column's top core and multicast down the column). The x rows
of a grid row are owned round-robin by its first 4 cores, each reading its next row while it multicasts the current
one, so the row reads are not bound by one core's NoC reads.
Each output tile is still one full-K accumulation in dest, packed straight to the output by the writer. It runs the
MLP gate/up projection with the SwiGLU epilogue and the dual GDN qkv + z projection wherever its x rows fit L1 in at
most two row passes (the add + RMSNorm prologue variants stay on the row-owning matmul).

## Narrow-N matmul

`tt/mm_nn.py`, kernels in `tt/kernels/mm_nn`. For the GDN out projection (K = 2048, N = 1024) minimal_matmul runs
well below the FPU peak at 4k-8k rows. Here grid column cx owns 2-3 output tile columns with their full-K weight slice
resident in L1 (K-blocks owned round-robin by 3 cores of the column, each reading its blocks and multicasting them
down the column), and grid row cy owns its tile rows, streamed as (row, K-block) chunks through a small ring (chunks
owned round-robin by the first 4 cores of the grid row, read ahead and multicast along it). Every output tile is one
full-K accumulation in dest, and there are no row passes.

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
- At `S_pad <= 512` the batched SDPA runs on a sub-grid: on 8x8 cores with q chunks of 256 when the batch has at most
  512 q128 work units (B x heads x S_pad / 128), else on 8 grid rows of full width. Whole rounds of work on fewer
  cores finish sooner than uneven rounds on all of them.
- The SDPA chunks are shrunk (k chunk first, q256 to q128 before that) until its static CBs fit below the lowest live
  L1 buffer, which matters on grids smaller than 12x10, where the core-local residual holds more rows per core.
- Longer rows (above 8192) use the windowed SDPA or the exact matmul-softmax core from the functional implementation.

## L1 placement

- Residual deltas that the next add + norm reads once go to L1 when their per-core share fits: the MLP down
  projection output (160 KB per core), the GDN out projection output and the attention o projection output (80 KB
  each). A larger budget makes document-shape programs clash with these buffers.
- The residual stream lives in L1 (interleaved) when one copy fits in about 280 KB per core and the padded length is
  at most 2048. Larger copies would overlap the largest static CB region (matmul CBs are capped to about 1.1 MB for
  the same reason); on an 11x10 grid a 16384-row stream is already too large and stays in DRAM. The attention gate and
  fused qkv programs also cap their CB plans by the live free L1 (`tt/attn_l1.py`), so a plan never clashes with an L1
  buffer on a smaller grid.
- The embedding output (the first residual) is produced in L1 under the same rule.
- Small tables (rope cos/sin rows for positions up to 8192) are gathered from precomputed device tables.

## Small batches

At 8 and 16 rows of 512 tokens (4096 to 8192 packed rows) the projections and the recurrence do not fill the device
with the large-batch configurations, so the following differ from the 32-row case:

- Recurrence folding (`gdn_fold` in `tt/gated_deltanet.py`): sequences of a small batch are folded behind each other
  into longer rows (the smallest fold with fold x S at most 8192 whose recurrence fits one wave of 32 heads, else the
  largest fold that fits), with the state reset at each sequence start, so the recurrence runs with more rows in
  flight.
- Norm gamma folding: the fused add + RMSNorm reader fetches only row 0 of the row-replicated fp32 gamma and
  replicates it in L1 instead of reading 128 KB of full gamma tiles per core, which made the op DRAM-bound at small
  row counts. The result is bit-identical.
- Attention gate (`gate_mul_2d` in `tt/gated_proj.py`): below 2 tile rows per core the gate projection and
  `attn * sigmoid(gate)` run as one 2D program (grid row = 8-tile output slice with its weight slice resident, grid
  column = block of tile rows with x multicast down it, the block-float sigmoid of the fused gate), and the SDPA
  output and the gated rows stay in L1 when each takes at most 80 KB per core, instead of three programs with DRAM
  round trips in between.
- Small-M matmul configs (`tt/mm_config.py`, `tt/mlp.py`): block sizes tuned for at most 4096 rows (for example a
  wider N block for the LoFi SwiGLU matmul, and M blocks of 16 or 8 with K blocks of 8 for the LoFi down projection at
  up to 8192 rows), and an additional tuned-block check before the attention gate matmul falls back to a 2D multicast
  linear.
- Core-local residual and L1 deltas, the gamma replicas and the row order of the add + norm (see Fused add + RMSNorm):
  at 1-3 rows per core that op is NoC- and DRAM-latency-bound rather than bandwidth-bound.
- Every constant tile or weight column that all cores read at kernel start (GDN gates, gated norm) is replicated and
  read from a per-core copy or page order.
- The row-owning matmul's norm prologue (`tt/mm_row.py`) and the fused qkv + q/k norm + RoPE reader (`tt/qkv_nr.py`)
  read their gamma rows the same way.

## Large batches

The fast paths above are sized for up to 16384 packed rows (residual stream and deltas in L1, add + RMSNorm
prologues, matmul blocks); past that the forward falls back to DRAM paths that run at about two thirds of the
throughput. A text batch above 16384 rows with rows of at most 2048 tokens is therefore split into the fewest
equal-sized groups of contiguous rows of at most 16384 rows each (`tt/batch_split.py`): ISL 1024 x 32 runs as two
groups of 16, ISL 2048 x 16 as two groups of 8 and ISL 2048 x 32 as four. Each group runs the unchanged forward, and
the outputs are concatenated on device in row order, all in one trace. Only fast rows are split (after the per-row
precise routing), and longer rows run unsplit.
