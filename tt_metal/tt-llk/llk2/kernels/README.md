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
