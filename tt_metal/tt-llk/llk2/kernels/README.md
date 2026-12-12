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
