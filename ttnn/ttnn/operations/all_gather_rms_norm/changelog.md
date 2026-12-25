# all_gather_rms_norm — changelog

## Phase 0 — fused norm-first all-gather + RMSNorm (one generic_op)

- **SUPPORTED**: dtype {float32, bfloat16} x fp32_dest_acc_en {True}; TILE; tile_aligned; rank {2, 3, 4};
  gamma {none, TILE, ROW_MAJOR sticks} x {float32, bfloat16}; DRAM INTERLEAVED; cluster_axis {0, 1};
  topology {Linear, Ring}; num_links {1, 2}. EXCLUSION: float32 + fp32_dest_acc_en=False.
- **Design**: workers square + row-reduce their block of the chip's slice (stock rms_norm's formats); the per-row
  fp32 partials are relayed chip to chip on the link-0 ports; the hub multicasts them; each worker combines its row's
  K = G * col_groups partials with one SFPU row reduce (exact fp32, same order on every chip) and normalizes its block
  (stock's op sequence: x * rinv, then * gamma); the ports relay the normalized slices (the fabric_all_gather
  example's transport, W-gather chunk walk).
- **Accuracy**: golden PCC 0.9999985 (bf16) / 0.9999997 (fp32), rel RMS 1.9e-3 / 1.6e-3. Against stock
  ttnn.all_gather + ttnn.rms_norm on the perf case: 0.0204 % of elements differ, by 1 bf16 ulp at most
  (rel L2 7.75e-5); stock itself differs from torch's once-rounded fp32 RMSNorm in 15.24 % (1 ulp max).
- **Golden**: 520 supported_pass, 0 supported_fail, 6320 xfail_expected, 0 drift, 0 wrong-mode (4x1 system mesh:
  cluster_axis 0, Linear). The perf-focus loose case pins a 1x4 mesh, which this box's system descriptor (4x1) cannot
  give the golden harness: it runs in the acceptance test and in `perf_focus_measure.py` on an explicitly opened 1x4.
- **Perf (perf-focus case, eval/ccl_perf.py protocol, 5 experiments)**: fastest chip 155.18 us, slowest 157.38 us,
  not dispatch-bound (max gap 0.28 us). SOL 36.0 us (measured / SOL 4.3x; measured - SOL 119 us). Stock 222.4 us
  (1.43x faster). Transport alone at this size (fabric_all_gather example, 1x4 line, 2 links): 120.2 us.
- **Breakdown (chip 0, AGRMS_ZONES=1)**: partials published 10.6 us; stats multicast 2.3 us; stats-tile scatter
  9.1 us; normalize + own-slice write until 32.4 us; transport 32.6 -> 154 us.
- **Issues found and fixed**: Ring wrap check — under a 2D fabric get_forwarding_link_indices answers for the
  long way round, so the wrap is now recognised by forwarding direction; the stage zones exhaust the device
  profiler's buffers under the 600-program timing protocol, so they compile in only with AGRMS_ZONES=1.
- **Tests added**: test_all_gather_rms_norm.py (acceptance, 7 cases), test_all_gather_rms_norm_precision_baseline.py
  (3 shapes vs torch + stock comparison), perf_focus_measure.py (ccl_perf on 1x4), zone_breakdown.py (profiler log).
