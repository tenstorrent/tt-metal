LLK 2.0 compute kernels that a ttnn program factory selects behind the switch (TT_LLK2), and the pieces they share.
See the llk2 README.md for the API.

- `kernel_args.h`: formats as named compile-time args (`LLK2_FORMAT_ARG`) and the Dest-mode check.
- `dit_norm.h` (namespace `llk2_dit_norm`): the steps of the DiT fused distributed norms
  (ttnn experimental/ccl dit_fused_distributed_{rmsnorm,layernorm}), each with 1.0's buffer protocol. Use it for
  any DiT norm kernel (the layernorm twin takes the gamma, row-sum and transpose pieces as they are):
  - `square_sum_streamed`: RMS PRE, sum(x^2) of a row streamed in blocks into one Float32 tile (pack L1 accumulate).
  - `row_sum`: reduce<Sum> of one tile by a scaler into column 0 (also 1.0's reduce<AVG>: the LLK has one path).
  - `transpose_tile`: 1.0 transpose_tile (through SrcA) of one stat tile, for the packed all-gather.
  - `inv_rms`: 1/sqrt(d * scale + eps) on a Dest tensor (SFPU); the overload without scale for a pre-scaled d.
  - `scale_rows`: x * (column 0 of a tile) (1.0 mul_tiles_bcast_cols), the 1/rms (or 1/std) step.
  - `apply_gamma`: x * (row 0 of the weight) (1.0 mul_tiles_bcast_rows).
  - `rope_rotate`, `rope_finalize`: the fused RoPE (matmul by the rotation tile; x * cos + rot(x) * sin in one Dest
    pass).
  - `peek_front_if`: peek a resident operand only some compile-time forms read.
  Specs are passed in by the kernel (declared at namespace scope): the device compilers reject reference variable
  templates as dependent template arguments inside a template.
- `dit_rmsnorm_fused.cpp`: twin of dit_rmsnorm_fused_compute.cpp (RMSNorm, streamed block-major POST, ring-2 packed
  all-gather or TP 1, broadcast weight, optional broadcast RoPE).
- `conv3d_compute.cpp`: twin of ttnn experimental conv3d compute.cpp (VAE): fast tilize of a tile row of patches,
  matmul [1, K] x [K, N], FPU add of the workers' partials (bf16 or Float32), row-broadcast bias, untilize; bf16
  data, fp32 Dest, out_subblock_h 1, K_t >= 2, full-block or streamed output (no fp32-exact tail, no operand split).
- `dit_layernorm_fused.cpp`: twin of dit_layernorm_fused_compute.cpp (Welford LayerNorm with the reciprocal table,
  streamed block-major POST, ring-2 (mean, var) all-gather merged by the equal-count Welford combine, or TP 1;
  broadcast weight and bias). Uses dit_norm.h's transpose, inv_rms, scale_rows and apply_gamma as they are.
- `minimal_matmul.cpp`: twin of ttnn experimental minimal_matmul compute_metal2.cpp (the Wan DiT linear layers):
  blocked matmul with L1 accumulation across K blocks (one llk::matmul per subblock per K block), ragged last M / N
  blocks by compile-time dispatch to the clamped subblock shape, epilogue copy / row-broadcast bias [+ gelu_tanh] or
  the addcmul ternary (bias, gate * scalar, + residual, rewritten in place in the intermediate DFB); split outputs.
  Not ported (the factory keeps 1.0): SwiGLU, a Float32 ternary gate, the matmul throttle, other activations.
- `layernorm.cpp`: twin of normalization layernorm.cpp for the Wan VAE RMSNorm (gamma, optional fused silu, tile or
  row-major I/O with tilize / untilize in the kernel): x^2 per block, reduce<Sum> into one Dest tile, * 1/W, rsqrt
  (Fast with APPROX), x * inv (column bcast), * gamma (row bcast). Intermediates move in whole blocks as 1.0.
- `layernorm_large_tensor.cpp`: twin of layernorm_large_tensor.cpp for the text encoder's Float32 RMSNorm (rows
  streamed twice; the running sum through the UnpackToDest `accumulate` buffer).
- `softmax.cpp`: twin of the attention softmax.cpp for its numeric-stable Float32 SFPU form (fp32 fold of max and sum
  with vec_max / vec_add, vec_reduce, exp, recip, column-broadcast sub / mul in groups of 3 + the broadcast tile).
- `bmm_large_block_zm_fused_bias_activation_metal2.cpp`: twin of the matmul bmm kernel for the fused row bias with
  packer L1 accumulation (or one K block) and the L1-accumulate-then-reload form without bias; subblocks as 1.0.
- `mcast_tail_reservation.cpp`: the empty compute body of the 1D multicast matmul's storage-only cores.
- `ternary_sfpu_col_scalar_bcast_ttt.cpp`: twin for the Float32 lerp with a broadcast weight (BCAST_C).
- `eltwise_sfpu.cpp`: twin of eltwise_sfpu_metal2.cpp for one-op chains (fill, clamp, silu, sin, cos; the factory
  picks the op with LLK2_UNARY_OP).
- `sdpa_streaming.h` (namespace `sdpa2`): the streaming SDPA K step shared by the SDPA kernels (one Q chunk against
  one K chunk of the online softmax on 1.0's CBs: S = QK^T with the partial-key mask stamp, seeded row max, P = exp
  on the packer, L as per-tile L1 sums, alpha, U = PV, SALAD corrections, per-row normalization). Rounds in 1.0's
  order (first P V row group split over QK-subblock-wide K blocks in L1, corrections added in L1): the kernel
  tolerance needs it. The key range is run-time (one instantiation; the ring kernel's text must fit beside its
  reader and writer). Use it for any streaming SDPA twin.
- `ring_joint_sdpa.cpp`: twin of ring_joint_sdpa.cpp's streaming path (sdpa_ring_v2): ring iterations, skipped and
  narrowed K chunks, m/L/U staging through the writer for more than one Q chunk per core.
- `sdpa.cpp`: twin of sdpa.cpp. 16-bit Dest: its streaming path (sdpa_standard_v2), padded last K chunk included.
  fp32 Dest (LLK2_DEST_FP32 = 1): its standard path with SDPA_EXACT_FP32_ROW_MAX (the VAE's attention): the SFPU
  row max over Tf32 copies (copy .straight = false, vec_max, vec_reduce Max), mul_scalar + Exact exp, the writer's
  padded mask added in place, first-column alpha and reciprocal, every in-place update of 1.0 as pop/reserve/push.
- `datamove.h` (namespace `llk2_datamove`): the shared steps of the small data-movement twins, each with 1.0's buffer
  protocol: `tilize_row` / `tilize_blocks` (1.0 kernel_lib tilize: fast plan for bf16 rows >= 2 tiles in 1.0's
  fast_tilize chunks of 4, 5 = 2 + 3; exact plan in Dest-section chunks for fp32 / width 1), `untilize_blocks`
  (1.0 kernel_lib untilize: fast for bf16 in and out at width >= 2, else pack untilize in the largest sub-width that
  divides the row and fits a Dest section), `format_of` (a DFB token's format). The selection on the host side is
  ttnn data_movement/common/llk2_datamove_select.hpp (one table, 1.0 source -> twin, with the forms each twin takes).
- `tilize_metal2.cpp`, `tilize_wh.cpp`: twins of ttnn kernel/compute/tilize_metal2.cpp (Tilize, TilizeWithValPadding,
  Embeddings) and tilize/.../tilize_wh.cpp (block factories): bf16 with 16-bit Dest (W < 256), fp32 with fp32 Dest
  and UnpackToDestFp32.
- `untilize_metal2.cpp`, `untilize_wh_metal2.cpp`: twins of untilize/.../untilize_metal2.cpp and untilize_wh_metal2.cpp
  (UntilizeWithUnpadding): bf16 / 16-bit Dest, fp32 / fp32 Dest / UnpackToDestFp32.
- `compute_untilize.cpp`: twin of the untilize codegen kernel (UntilizeCodegen, ProgramDescriptor, positional CT args
  [cnt, Wt, cb_in, cb_out, max_bct]; formats come in as named args in_format / out_format): bf16, 16-bit Dest.
- `eltwise_typecast.cpp`: twin of copy/typecast eltwise_typecast.cpp (fp32 Dest): Float32 -> Float16_b (unpack to
  Dest), Float16_b -> Float32, Float16_b -> UInt8 (row-major chunked factory too).
- `transpose_wh_metal2.cpp`, `transpose_wh_metal2_rta.cpp`: twins of kernel/compute/transpose_wh_metal2.cpp (compile-time
  NHtWt; nlp_create_qkv_heads) and data_movement/transpose/.../transpose_wh_metal2.cpp (runtime NHtWt; tiled permute):
  bf16 / UInt16, 16-bit Dest.
- `transpose_xw_rm_single_tile_size.cpp`: twin of the row-major permute's transpose_xw kernel (x = w = 32): tilize one
  tile, transpose it through Dest, pack it untilized back to rows. Selected for UInt16 only (bf16 tensors reach it
  as UInt16 on Blackhole; the only traced and tested form).
