# matmul_reduce_scatter — verification report (Stage 3)

## What the self-review fixed

| Finding | Fix |
|---|---|
| Per-size L1 scratch tensors (cb_send / landing backing) were cached forever: across golden signatures they filled L1 (budget fell to 64 KB → 30 "no split fits" failures) | Removed the scratch: every chip declares the same CB list (group-wide max capacities), so each CB has one address on every chip; the send / landing CBs also span the port cores, which read the address with `get_write_ptr` |
| Descriptor cache keyed by tensor addresses: 4.65 ms of Python on every miss (the model changes W every call) | Per-chip programs cached per call signature; a call patches (A, W, OUT) into the cached common args and assembles the MeshProgramDescriptor (0.43 ms/call measured with alternating weights) |
| Port sender could hold all staged pages while waiting for one more (deadlock on 1-tile pieces) | Never hold staged pages while waiting |
| Multi-page `cb_pop_front` could straddle the CB end (watcher assert under `--dev`) | Pop one page at a time |
| bf16 output used the packer's fp32→bf16 conversion, which is not round-to-nearest-even (~7.6% of elements ≠ `ttnn.typecast(stock)`) | Final add fused with an SFPU `Typecast<Float32, Float16_b>` in DEST before the pack |
| Stage zones unconditional: profiler buffer overflow under the perf protocol | Zones stay in every kernel, compiled in only with `MRS_ZONES=1` |

Registry: four declarations inline, `alignment` tagger reads (A shape, W shape), `validate()` checks SUPPORTED then
EXCLUSIONS and raises `UnsupportedAxisValue` / `ExcludedCell`; no INVALID in the op file; cluster-capability problems
(num_links above discovered, Ring without a wrapping config / wrap link, size-1 axis, scattered dim not splitting into G
tile blocks, non-DRAM-interleaved inputs) raise `ValueError`.

## Golden (`generated/solo_golden/matmul_reduce_scatter/stage3`, `eval.verify_supported`)

| Category | Count |
|---|---|
| supported_pass | 166 |
| xfail_expected | 312 (bf8b activations, bf4b weights) |
| xpass_drift | 0 |
| xfail_wrong_mode | 0 |
| supported_fail | 2 — `test_fabric_config[FABRIC_1D_RING-…]`: setup error, the box offers only a 2x1 mesh under 1D ring (not the op) |
| no_axes (regression tests) | 3 passed |

`eval/eval_test_runner.sh` refuses this checkout (ttnn loads from the shared build), so the suite runs through
`tests/.../run_golden.sh` (run_safe_pytest + junit + axes plugin + classify_failures). The directory-level run crashes in
the suite's collection hook (`extras` NOTSET for the empty LOOSE_CASES / ring-mock parametrizations on a 4x1 system
mesh), so `test_golden.py::test_op`, `test_regression.py` and `test_fabric_configs.py` are run by path.

## Precision (fp32 torch sum of the device-quantized partials; bf16 A, bf8b W, HiFi4, 1×4 line)

| Shape | Output | PCC | max abs | mean abs | rel-RMS | got/true median (p99−p1) |
|---|---|---|---|---|---|---|
| 640×1792 · 1792×5632, scatter −1 | fp32 | 0.9999999 | 9.0e-3 | 9.4e-4 | 6.2e-4 | 0.99963 (2.2e-2) |
| 640×640 · 640×5632, scatter −1 | bf16 | 0.9999985 | 3.3e-2 | 2.5e-3 | 1.8e-3 | 0.99957 (2.2e-2) |
| 2048×2048 · 2048×4096, scatter −2 | bf16 | 0.9999985 | 3.7e-2 | 2.5e-3 | 1.8e-3 | 0.99957 (2.2e-2) |

Bit-exact vs stock: 0 differing elements on every chip for both model cases and two more seeds, fp32 and bf16 outputs
(`test_bit_exact_vs_stock`).

## Recommendations that are not refinements

- **Ring is unverified on device here**: the box has no wrap link, the golden suite prunes Ring cells and the ring
  mock collects nothing; the Ring schedule (both directions, G//2 forward / the rest backward, unbalanced) shares every
  kernel path with Linear and its per-direction send/arrival lists are checked for consistency on the host
  (`assert my_sends == peer_arr`, verified for G = 3, 4, 8), but it needs a run on a Galaxy torus before deployment.
- The golden harness's collection hook crashes on an empty parametrization (`fabric_config_of` with NOTSET extras);
  a guard there would let the whole directory run on a 4x1 box.
- Pieces at slice edges travel whole (padded tiles are computed and sent but never stored): free on the model shapes,
  wasted link bytes on ragged golden shapes.

## Final state (after Refinement 1 and Perf 1–2)

| Category (`generated/solo_golden/matmul_reduce_scatter/final`) | Count |
|---|---|
| supported_pass | 478 |
| xfail_expected | 0 (every TARGET value is in SUPPORTED) |
| xpass_drift / xfail_wrong_mode | 0 / 0 |
| supported_fail | 2 — the FABRIC_1D_RING setup errors (the box opens only a 2x1 mesh under 1D ring) |
| regression tests | 3 passed |

Bit-exact vs stock after the perf rounds: acceptance `test_bit_exact_vs_stock` (2 model cases + 2 more seeds, fp32 and
bf16 outputs) 0 differing elements on every chip; `perf_focus_measure.py` re-checks `torch.equal` vs stock before every
timing.

| Perf (ccl_perf protocol, 1×4 FABRIC_2D, fp32 out) | fastest | slowest |
|---|---|---|
| K=1792, Phase 0 | 320.2 µs | 333.3 µs |
| K=1792, final | **271.9 µs** | **284.9 µs** |
| K=640, Phase 0 | 256.2 µs | 262.9 µs |
| K=640, final | **251.7 µs** | **258.7 µs** |
| stock in the model (linear + reduce_scatter, slowest chip) | 493.3 µs (K=1792) | 440.7 µs (K=640) |

What is left: the end chips' outgoing links carry 10.81 MB of fp32 per call and run at ~23.8 GB/s per link (the isolated
stream bench reaches 24.0 at best), ~227 µs; plus ~35 µs (K=1792) / ~17 µs (K=640) before the first piece is staged.
Only fewer bytes (impossible with fp32-exact partials, short of a 24-bit tf32-significant wire packing done on the RISCs)
or a faster router / more links would move the transport term.
