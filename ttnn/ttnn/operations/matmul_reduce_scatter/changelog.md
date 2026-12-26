# matmul_reduce_scatter — changelog

## Phase 0 — core implementation

- **SUPPORTED**: dtype {bfloat16}; weight_dtype {bfloat16, bfloat8_b}; layout {TILE}; alignment {tile_aligned};
  cluster_axis {0, 1}; scatter_dim {-1, -2}; topology {Linear, Ring}; num_links {1, 2}. Keyword `output_dtype`
  {bfloat16, float32}.
- **Design**: one generic_op (MeshProgramDescriptor, one program per chip). 2D-multicast matmul on up to 11×10 cores
  (A resident per round for column stripes / W for row bands), partials packed fp32 in L1; the stock line chain run
  as an L1-landing relay: each matmul core adds its own partial to the arrival (`add_tiles(cb_partial, cb_land)`, two
  fp32 CB operands) and hands the sum to a port core (one per link and direction) that pulls it and writes it over the
  fabric into the same core's landing slot on the neighbour. Ready fence + per-round credits on persistent global
  semaphores; one flushed arrival increment per 8 cores.
- **Accuracy**: bit-exact with stock `ttnn.linear(fp32, HiFi4, fp32 DEST)` + `ttnn.reduce_scatter(Linear)` on the two
  Mistral-5-Flash cases and two more seeds (0 / 901,120 elements differ on every chip, fp32 output); the bf16 output
  equals `ttnn.typecast(stock)` (final sum rounded to nearest-even by an SFPU typecast in DEST; the packer's own
  fp32→bf16 conversion differed in ~7.6% of elements). Precision vs fp32 torch (bf8b W): PCC 0.9999999, rel-RMS 6.2e-4
  (fp32 out).
- **Golden** (box: 4 Galaxy chips, system mesh 4x1; `test_op` + `test_regression` + `test_fabric_configs`):
  166 supported_pass, 312 xfail_expected, 0 xpass_drift, 0 xfail_wrong_mode; 2 FABRIC_1D_RING cells error at mesh
  open (the box offers only a 2x1 mesh under 1D ring — not the op). Ring cells are pruned on this box (no wrap link)
  and `test_ring_mock.py` / LOOSE_CASES collect nothing on the 4x1 system mesh.
- **Perf** (perf_focus_measure.py, eval/ccl_perf protocol, 1×4 FABRIC_2D, fp32 out): K=1792 320.2 µs fastest /
  333.3 µs slowest; K=640 256.2 / 262.9 µs (stock in the model: 493 / 441 µs). Not dispatch-bound (gap 0.42 µs).
  Host: 0.43 ms per call with changing tensor addresses (per-chip programs cached per signature, addresses patched).
- **Issues fixed during build/verify**: port sender held staged pages while waiting (deadlock on 1-tile pieces);
  multi-page `cb_pop_front` straddled the CB end (watcher assert); per-size scratch tensors leaked L1 across call
  signatures → identical CB lists on every chip (same addresses) instead; packer fp32→bf16 not RNE → SFPU typecast.
- **Tests added**: `test_matmul_reduce_scatter.py` (accuracy 6 shapes, bit-exact 4 cases × 2 output dtypes, each
  partial once), `test_matmul_reduce_scatter_precision_baseline.py`, `perf_focus_measure.py`, `run_golden.sh`,
  `debug_util.py`, `tools/zones.py`.

## Refinement 1 — Narrow operand formats: bfloat8_b activations and bfloat4_b weights

- **SUPPORTED**: dtype += bfloat8_b; weight_dtype += bfloat4_b (TARGET reached on every axis).
- Reused: the whole path (operand CB pages and the multicast sizes already follow the tensor's tile bytes; the matmul
  helper unpacks block floats). Added: nothing but the two SUPPORTED values.
- **Golden slice** (`test_op` -k bf8b-activation / bf4b-weight cells + the 640×1536×2048 shape): 320 passed, 0 failed.
  Precision probe (4x1, cluster_axis 0): bf8b×bf4b PCC 0.999999, rel-RMS 1.6e-3; bf16×bf4b 0.999993 / 5.0e-3.
- Acceptance test 12/12 (bit-exact cases untouched).
