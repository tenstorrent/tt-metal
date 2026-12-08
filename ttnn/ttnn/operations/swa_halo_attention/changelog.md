# swa_halo_attention changelog

## Phase 0 — fused halo exchange + window attention + ring update

- **SUPPORTED**: dtype bfloat16, ring_dtype bfloat8_b, fp32_dest_acc_en True (= TARGET). INPUT_TAGGERS {}, EXCLUSIONS [].
- **Design**: one generic_op dispatch over a MeshProgramDescriptor; per chip 116 worker cores (4 streams = kv group ×
  head half, bands of 2-3 query tiles), a ring core (old ring → bf16 scratch rows, then the bf8 ring write with a
  per-row merge), 2 fabric cores (ready handshake, the peer's halo / new-ring rows into its persistent DRAM scratch,
  arrived inc). All chunk geometry (runs, halo sources, masks, ring rows) is derived on the device from start / end.
- **Accuracy**: PCC 0.999998 over all 8 chips' real rows (composite: 0.999998); rel-RMS 0.0024; max abs 0.009; ring
  rows within one bf8 step, untouched rows bit-identical.
- **Golden**: 8/8 under `scripts/run_safe_pytest.sh` (golden cell, perf loose case, chunk sequence, back-to-back bit
  identity, trace replay with restaged scalars, 3 contract refusals). Under `eval/eval_test_runner.sh` 7/8: the trace
  replay test cannot capture because the runner's L1 profiler disables the program cache (harness issue).
- **Perf**: ~274-278 us per chip (device kernel duration, perf-focus case); SOL 57.9 us; composite 315-335 us.
- **Issues found and fixed during build**:
  - FABRIC_2D routes by (mesh id, chip id); a hop count sent every chip's packets to chip 0 (hang).
  - The bf8 packer rounds a 16-value group's max across the binade (1.99 → 2.0), coarsening the group to 2× the step;
    values are truncated to 6 fraction bits in DEST first (SFPU bitwise AND as a custom chain element).
  - The fabric write helper reuses one packet header and sends it with a non-blocking NoC write: flush after every
    write, or a packet can leave with the next packet's destination (intermittent wrong ring / halo rows).
- **Tests added**: `test_swa_halo_attention.py` (acceptance: 6 chunk geometries, a 3-call sequence, default config +
  refusals), `test_swa_halo_attention_precision_baseline.py`, `test_swa_halo_attention_perf.py`,
  `test_swa_halo_attention_debug.py`.
