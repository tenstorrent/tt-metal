# all_gather_rms_norm — changelog

## Phase 0 — gather-first, multicast transport, stock statistics (bit-exact)

- **SUPPORTED**: dtype {float32, bfloat16}; fp32_dest_acc_en {True}; layout TILE; alignment tile_aligned; rank 2-4;
  gamma {gamma, no_gamma} × {float32, bfloat16} × {TILE, ROW_MAJOR sticks}; memory_layout INTERLEAVED;
  cluster_axis {0, 1}; topology {Linear, Ring (line schedule; Ring validated against the live cluster)}; num_links {1, 2}.
- **Design**: every chip multicasts its raw slice into every peer's output (fabric chip-level multicast, one stream per
  direction and link, fused write + increment per row to the row's stats core). One stats core per tile row runs a copy
  of ttnn.rms_norm's statistics (layernorm_large_tensor.cpp:295-382) over the full gathered row in column order as the
  slices land; its 1/RMS tile goes to the normalize workers (contiguous output-tile ranges over the whole grid), which
  normalize in place. Ready fence through a hub core (global-semaphore counters, re-armed by decrement).
- **Accuracy**: bit-identical to `ttnn.all_gather` + `ttnn.rms_norm` on the perf case (0 differing elements on every
  chip; 3 seeds in the acceptance test plus the prompt's N(0.05, 0.7) distribution in the precision test). bf16 PCC
  0.9999985, rel RMS 1.88e-3 vs fp32 torch.
- **Golden**: 520 supported_pass / 0 supported_fail / 6320 xfail_expected / 0 drift (4x1 system mesh).
- **Perf (perf case, eval/ccl_perf protocol, 5 experiments)**: fastest chip 176,985 ns, slowest 178,630 ns
  (4.91x SOL, +140.9 µs over SOL 36,045 ns; stock 222,400 ns; earlier non-exact norm-first pilot 155,184 ns).
- **Issues fixed during build**: the writer shipped the column 1/RMS tile before stock's in-place `unary_bcast`
  replaced it (output valid only in column 0) — the broadcast now goes to its own fp32 CB (same op and format).
- **Tests added**: test_all_gather_rms_norm.py (7 shapes + `test_bit_exact_vs_stock`, 3 seeds),
  test_all_gather_rms_norm_precision_baseline.py, perf_focus_measure.py (ccl_perf on an explicit 1x4 mesh),
  zone_breakdown.py.
