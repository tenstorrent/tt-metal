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
