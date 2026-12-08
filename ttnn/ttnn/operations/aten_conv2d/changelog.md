# Changelog: aten_conv2d

## Adopted — conv2d_nhwc as the core of aten_conv2d (Phase 0)
- **Date**: 2026-12-04
- **Where from**: `conv2d_nhwc`, codegened by tt-ops-gen at `origin/ipotkonjak/conv2d-opgen-op` `9cb3da9589e` (tag
  `conv2d-eval/after-perf-round-3`) on this clone's base `933469be6f6`; its history (Phase 0, Refinements 1-7, Perf 1
  tournaments 1-3) follows below, unchanged.
- **What was done**: copied the op unchanged into `ttnn/ttnn/operations/aten_conv2d/` (kernels' `#include` paths
  repointed to `operations/aten_conv2d/kernels/`) as the internal NHWC core; added `aten_conv2d.py` — the ATen entry
  points `aten_conv2d` / `aten_conv2d_prepare_weight` with their final signatures, `Conv2dWeight`, the ATen registry
  (io_format, dtype, layout, bias_mode + 7 shape facets) and the ValueError contract. Phase 0 SUPPORTED: io_format []
  (NCHW I/O and device-side weight preparation are Refinement 1), dtype [bfloat16] (float32 is TF32-class in the core:
  Refinement 4), every shape facet. Added `probes/phase0_core_probe.py`.
- **Derived** (probe on chip 2 of bh-lb-14, the golden bounds): the core passes all 23 bfloat16 golden shapes through
  its NHWC entry (TILE in / out; (2,2560,32,32) 3x3 only with ROW_MAJOR input — the TILE plan overflows L1 by ~6.5 KB),
  rel RMS 0.0011-0.0017; all 4 float32 cases miss the float32 bound by 2^8 – 2^10. Device times per SDXL shape: the Phase 0
  table in op_requirements.md.
- **Supplied by the user**: the ATen contract (NCHW in / out inside the op, torch-layout weights prepared on the device,
  [O] bias), the golden shapes (SDXL UNet / VAE at 1024², torch-tt's OpInfo samples), the tolerances' basis (float32
  accumulation of bfloat16; torch-tt's float32 goldens), the refinement queue.
- **Golden suite**: `eval/golden_tests/aten_conv2d/` (27 cases + 2 numerics tests): 0 passed, 29 xfail_expected.

---

## Refinement 1 — The ATen entry: NCHW in and out inside the op, weights prepared on the device, the [O] bias
- **Date**: 2026-12-04
- **What was done**: `SUPPORTED["io_format"] = ["nchw"]` over the whole Phase 0 rectangle (op_design.md "aten_conv2d
  NCHW entry").
  - `aten_conv2d_prepare_weight`: one device program (`kernels/aten_conv2d_prepare_weight.cpp`, `aten_conv2d_device.
    prepare_weight_device`) writes the core's banded, tap-strided K layout from either form (4-D `[O, I/G, kh, kw]`:
    one `kh`-face-row read per (co, ci) plane; 2-D `[O, I/G·kh·kw]`: the source-tile rectangle of each unit), element
    moves by RISC loads / stores, whole-tile writes. Bit-exact vs the host reference on 20 cases.
  - `aten_conv2d`: one program, three phases with grid barriers (atomic increments on the first core's semaphore,
    polled): A converts x's NCHW tiles into an NHWC tile scratch (the reader reads the 32 channels' tiles / half-tiles
    whole and gathers channel×pixel tiles from face rows; compute `transpose_tile`s them; the writer writes them), B is
    the adopted core unchanged on that scratch (TILE in / out), C converts the core's NHWC output back (reader reads,
    compute transposes, the writer gathers each output channel's rows and writes whole tiles / half-tiles with zeros in
    the padding). Work units = 16- or 32-row half / whole cubes (knob `NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE`), dealt
    round-robin over the program's cores; double-buffered reader / writer scratch; 4 tiles per DEST section.
  - The `[O]` bias: the reader stages row 0 of the caller's bias tiles once per call and builds each bias K-tile in its
    weight slot from it (row 0) plus zero copies (rows 1..31 face the ones panel's zero columns; the caller's rows are
    garbage / NaN).
  - Core changes, all behind `ConvGeometry.nchw`: `_cb_layout` returns the final layout (no im2col row ring, one-page
    untilize token, the phase CBs, the bias tail) so the solve budgets what the program allocates; the
    `untilize_into_window` window pitch is exact for the plan (`_nchw_spill`) — 0 margin for a 32-wide image, which is
    what makes `unet_up0_cat2560_3x3` (the Phase 0 L1 overflow) fit; tile-direct and the first-fill split are off.
  - First build (measured, replaced): the conversion inside each window fill (writer-staged face rows, reader gather into
    the fill ring, compute's untilize transposing into the window, output tiles transposed and scattered as 32 B face
    rows). It passed all 24 cells but ran 2.5–7.7× the core (unet_l0 3982 µs, unet_shortcut_1x1 609 µs, vae_128_1024
    39.8 ms): the core's 1–16-row blocks made every fill re-read a few 32–128 B face rows of each channel tile (≈10×
    the input bytes in tiny DRAM transactions) — zones: reader gather 1.8–3.2 ms per core on unet_l0 vs a short matmul.
- **Accuracy achieved**: PCC 0.9999986–0.9999988, relative RMS 0.00158–0.00168 (gate 0.0026) on opinfo_groups2,
  nonaligned_45x77, unet_l2_896x1152, unet_conv_in, unet_conv_out, unet_l0_3x3, unet_up0_cat2560_3x3, unet_down0_s2,
  vae_512_128 — the core's own numbers (HiFi4, float32 accumulation, unchanged).
- **Golden test progress**: 24 passed / 5 xfailed of 29 (the 23 bfloat16 cases + `test_prepared_weight_reused_across_
  call_sites` pass; the 4 float32 cases and `test_float32_identity_keeps_low_bits` xfail on dtype, as planned).
- **Perf (the baselines of Refinements 2 and 5)**: µs per call by trace replay (device time + the per-program dispatch,
  the Phase 0 method), chip 2, the ATen entry next to the core's NHWC TILE entry in the same run
  (`probes/r1_aten_probe.py`); "Phase 0 best" = the best of the core's RM / TILE times in op_requirements.md. Small
  cells jitter ±10–30 % between runs (unet_shortcut_1x1 measured 251 / 299 / 353 µs in three runs).

  | Case | ATen entry | core TILE (same run) | ATen / core | Phase 0 best (RM / TILE) |
  |---|---|---|---|---|
  | unet_conv_in | 361 | 134 | 2.69 | 134 |
  | unet_conv_out | 613 | 354 | 1.73 | 460 |
  | unet_l2_3x3 | 4924 | 4710 | 1.05 | 4750 |
  | unet_up0_cat2560_3x3 | 9720 | L1 overflow | — | 9529 (RM) |
  | unet_up0_cat1920_3x3 | 7331 | 7053 | 1.04 | 7052 |
  | unet_up0_shortcut_1x1 | 547 | 601 | 0.91 | 291 |
  | unet_l0_3x3 | 1130 | 676 | 1.67 | 625 |
  | unet_down0_s2 | 741 | 330 | 2.24 | 305 |
  | unet_l1_3x3 | 1384 | 814 | 1.70 | 796 |
  | unet_shortcut_1x1 | 353 (251–353) | 81 | 3.1–4.4 | 78 |
  | unet_up1_cat960_3x3 | 2425 | 1487 | 1.63 | 1292 |
  | unet_up2_cat640_3x3 | 2619 | 1894 | 1.38 | 1258 |
  | vae_512_128 | 1573 | 960 | 1.64 | 750 |
  | vae_512_256 | 5459 | 3835 | 1.42 | 3325 |
  | vae_256_512 | 5954 | 3175 | 1.88 | 3039 |
  | vae_128_1024 | 10264 | 5377 | 1.91 | 2705 |
  | vae_conv_out | 6500 | 3896 | 1.67 | 1711 |

  Bound: phase B is the core (its Phase 0 plans and times); phases A and C are DRAM-bound at ~250 GB/s effective with
  whole-tile / half-tile transfers (zones, unet_l0: A ≈ 170 µs, B ≈ 710 µs, C ≈ 180 µs; unet_shortcut_1x1: A ≈ 70 µs,
  C ≈ 100–140 µs around a ~50 µs core) and serialized with B by the grid barriers. The "≤ ~15 % over the best NHWC time"
  target is not met (not gating): the conversion is not overlapped. Next lever (Refinement 5): overlap — per-band
  readiness flags instead of the grid barriers, or the core reading NCHW directly with tall channel-chunked windows
  (whole half-tile reads per fill). Weight preparation (once per weight): ~309 µs for unet_l0's 320×320×3×3 (4-D),
  ~65 µs for unet_shortcut_1x1 (2-D), device time.
- **Issues encountered**: (1) the per-fill in-L1 conversion was DRAM-transaction bound (above) and was replaced; (2) a
  hang while switching designs: a string-based revert missed a clang-format-wrapped line (`fill_reads ... && !nchw`), so
  the writer never read the core's fill tiles — found by bisecting host / kernel differences (phases skipped, CBs and
  semaphore removed, flag off); (3) whole-tile vs half-tile conversion units trade DRAM efficiency against load balance
  per shape, hence the knob; (4) `scripts/run_safe_pytest.sh` with `-k` / node ids fails test collection in this
  checkout (`eval.golden_tests.aten_conv2d` not found); whole-file runs and `tt-probe.sh` work.
- **Tests added**: `tests/ttnn/unit_tests/operations/aten_conv2d/test_aten_conv2d_prepare_weight.py` (20: both weight
  forms × 10 geometries, bit-exact vs the host layout), `test_aten_conv2d.py` (a repeated call adds no program-cache
  entry, the first adds exactly one; both outputs checked), `test_aten_conv2d_debug.py` (5 deterministic small cases),
  `bench_aten_conv2d.py` (profiling bench, not collected), `conftest.py` (module device); probe
  `ttnn/ttnn/operations/aten_conv2d/probes/r1_aten_probe.py` (ATen vs core timing + golden check).

---

## Refinement 2 — Speed up the 32x32 large-K regime (C ≥ 1280): L2 and the up block's concatenated inputs
- **Date**: 2026-12-04
- **Bound (measured first)**: L2 through the ATen entry, 4912 µs device (A ≈ 88, core ≈ 4765, C ≈ 60). Plan `bm 1 /
  bn 8 / bk 2`, per-core weight reads (no whole-N multicast fits L1 next to the C-wide window): every (m-block,
  n-block) unit re-read its weight column, 1.9 GB per call. Ablation, weight DRAM reads stubbed: 4912 → 1030 µs →
  weight-DRAM bound. `compute_unit` p50 2.98 ms vs max 4.77 ms on equal unit counts (contended DRAM reads).
- **What was done** (op_design.md "The 32×32 large-K regime", regime R13; l1_ledger.md R13 profile):
  1. **n-grouped weight multicast** (`WEIGHT_MCAST_N_GROUPS`): a 2-D core grid — `nnb` bands of whole grid rows, band g
     owns n-block g, its cores split the m-blocks (unit stride `nnb`, CT `unit_stride`, `conv2d_nhwc::unit_at` /
     generalized `unit_fills_window` in all three kernels), each band runs the R4 lockstep on its own weight stream with
     rotating injectors (`WEIGHT_MCAST_N_GROUPS_ROTATE`; cat2560 2393 → 2187 µs, L2 flat). The solve prices grouped
     candidates (activation × nnb, weights × upc per band, one-unit-per-core-of-a-group `block_m` cap). Gate: only
     when no whole-N multicast plan fits (grouped measured slower where one does: unet_down0_s2 666 → 721,
     unet_shortcut_1x1 252 → 323, unet_up1_cat960 2228 → 2461, vae_512_128 1569 → 1658, vae_512_256 5449 → 6214; the
     gate keeps them on their old plans). L2 4927 → 878 µs, cat2560 9716 → 2393, cat1920 7333 → 2343 (trace).
  2. **Grouped plans' L1 profile** (`Plan.nchw_k / fill_ring_cap` → `Formats`): NCHW phase scratch sized at the plan's
     exact unit height (64 KB instead of 128 KB), a one-batch fill ring (`NGROUP_FILL_RING_MAX_BYTES`): cat1920 → bm 3 /
     bn 8 / 5 groups at one unit per core, 2343 → 1302 µs; L2 878 → 845.
  3. **No shallow-slot stall term for grouped plans** (`NGROUP_MCAST_SHALLOW_STALL = 0`): bigger K-blocks; cat1920
     1302 → 1216, L2 845 → 832.
  4. **Progressive first window fill** (`UIW_PROGRESSIVE`, compute `uiw_progressive`, `cb_window_stage`): stage s (the
     window rows tap row s first needs) is untilized right before the first K-block reading tap row s, so only tap
     row 0's rows precede the matmul; later stages fenced pack → unpack by a compute-internal token. L2 832 → 801,
     cat1920 1216 → 1163, cat2560 2200 → 2056.
  - Levers measured and left at their defaults: injector prefetch (`WEIGHT_MCAST_PREFETCH=1`: L2 878 → 876, cat2560
    2393 → 2395, flat); steering the solve to fewer, larger steps on cat2560 (`MCAST_BYTES_PER_UNIT` 1200 → bm 1 / bn 8:
    2375 vs 2181, slower). Added an ablation hook: `TT_CONV2D_NHWC_DEFINES="SKIP_COMPUTE=1"` (kernel defines).
- **Result (device kernel duration, profiler, chip 2 of bh-lb-14; trace µs per call in brackets)**:

  | Case | ATen baseline (R1, trace) | Now: device [trace] | Target | FPU floor (HiFi4) | Bound now |
  |---|---|---|---|---|---|
  | unet_l2_3x3 | 4924 (4912 device) | **792** [801] | ≤ 800 ✓ | ~400 | compute (matmul ~500 incl. ~90 µs of tilize) + the serialized A ~88 / stage-0 fill ~100 / C ~60 |
  | unet_up0_cat1920_3x3 | 7331 | **1155** [1163] | ≤ 1200 ✓ | ~600 | compute (136 steps) + A / fill / C |
  | unet_up0_cat2560_3x3 | 9720 | **2040** [2056] | ≤ 1600 ✗ (gap 1.28×) | ~790 | window fills: 3 per core (upc 3), ~200 µs each, DRAM-bound (10 groups each re-read the activation, ~210 MB), the 2nd / 3rd serialized with compute (one window page fits) |
  | unet_up0_shortcut_1x1 | 547 | 540 [547] (unchanged plan) | ≤ 200 ✗ | ~90 | the NCHW phases: A ≈ 130 + C ≈ 78 µs already exceed the target (zones); core ≈ 270 |
  | unet_l2_896x1152 (report) | 8916 (trace, same run) | [2119] | report | ~400 | W_out = 36 → TILE row-pitch output spends 2 M-tiles per 36-px row (112 M-tiles for 63 real); bm 2 / upc 3 |

  SOL / gap: cat2560's next lever is multicasting each window fill down the column of cores that share an m-block
  (a rectangle with one-row groups, nnb = 10: activation DRAM /10), or channel-chunked windows (K order (chunk, tap))
  to free the C-wide window's L1 (696 KB at C = 2560); progressive look-ahead fills need the writer to drain outputs
  before it finishes pushing the next fill (else a deadlock against an output CB smaller than a unit). The 1x1 needs
  Refinement 5's overlap of the NCHW conversion (A + C alone > 200 µs).
- **No regression** (trace, same session, golden check PASS): unet_l0_3x3 1132 (R1 1130), unet_shortcut_1x1 254 (252),
  unet_down0_s2 662 (666), unet_conv_in 361 (361), vae_512_128 1569 (1569), nonaligned_45x77 102,
  unet_up0_shortcut_1x1 547 (546). Every non-grouped cell solves to a byte-identical plan (host diff over all 23
  bfloat16 golden cases); only unet_l2_3x3, the two up0 concatenations and unet_l2_896x1152 change.
- **Accuracy achieved**: relative RMS 0.00167 (gate 0.0026), PCC ≥ 0.99997 (float32 corrcoef) on unet_l2_3x3,
  unet_up0_cat2560_3x3, unet_up0_cat1920_3x3, unet_l2_896x1152 — HiFi4, float32 partials, unchanged.
- **Golden test progress**: targeted slice 6 / 6 passed (the four grouped cells + unet_up0_shortcut_1x1 +
  nonaligned_45x77); full suite not re-run here (expected 24 passed / 5 xfailed, unchanged).
- **Issues encountered**: (1) `scripts/run_safe_pytest.sh --profile` wrote no device log until `TT_METAL_HOME` was
  pointed at this checkout (the shell's points at another tree); `--no-py-zones` is not in this checkout's script.
  (2) The first grouped solve leaked a larger `block_h` into rowstream plans (conv_in, nonaligned_45x77): rowstream is
  now derived from the ungrouped solve. (3) Weight preparation (once per weight, out of scope) measured 4.5 / 6.6 /
  8.9 ms device for the L2 / cat1920 / cat2560 weights.
- **Tests added**: `tests/ttnn/unit_tests/operations/aten_conv2d/test_aten_conv2d_ngroup.py` (3 shapes pinned to the
  grouped path: idle group cores with receive-only steps, a ragged last m-block on the progressive fill, two-row
  groups without bias; golden check); probe `probes/r2_knob_probe.py` (knob / patch A/B by trace replay + golden check).

## Refinement 3 — Host plan caching: an eager call under 1 ms of host time for a repeated shape
- **Date**: 2026-12-04
- **What was done** (perf, host side; the device program is the same):
  - **Buffer addresses → common runtime args.** The reader and the writer read every buffer address (activation /
    weight / bias / output; the NCHW entry's x and output) from one common-RT-arg list
    (`kernels/conv2d_nhwc_common.hpp` `ADDR_*`, host `conv2d_nhwc_program_descriptor.buffer_addresses`). Per-core RT
    args now hold only plan-derived values (unit range, shard / core indices, the barrier core), so they are identical
    on every call of one signature. The multicast channel's RT offset follows automatically (it is appended after the
    longest per-core list).
  - **Per-signature program cache** (`aten_conv2d.call_signature` → `aten_conv2d_device.NchwProgram`). The key is
    everything `validate()` and the plan read: x's shape / dtype / layout / storage / placement, the prepared weight's
    layout parameters (O, I/G, kernel, groups, dtype), the bias's presence and properties, the canonical stride /
    padding / dilation and groups, the output placement, the device id and worker grid, and the plan's env knobs
    (`PLAN_ENVS`). It contains no buffer address. A hit skips `validate()` (only calls that passed it are stored), the
    geometry and the solve. It allocates the output and the two NHWC scratch tensors, patches the address list in place
    (`set_buffer_addresses`: `descriptor.kernels` yields references, so this is two 6-word lists) and dispatches the
    same descriptor. The structural hash is memoized in `custom_program_hash`. FIFO-bounded at `PLAN_CACHE_SIZE` = 256
    signatures. `clear_plan_cache()` is provided for in-process knob experiments. A malformed call (bad types, a host
    tensor, bool stride, ...) gets no key and takes the full `validate()`, so the ValueError / NotImplementedError
    contract holds per call.
  - Reused: the core descriptor builder unchanged except the address list; `split`/`Mcast`/CB code untouched. Added:
    `buffer_addresses` / `set_buffer_addresses` / `plan_env`, `NchwProgram` / `build_nchw_program` (replaces
    `conv2d_nchw_device`), `call_signature` + the cache in the op file.
- **Measured host time** (wall time of the Python call returning, median of 20 back-to-back calls after 2 warm-ups,
  no synchronize in the loop; chip 2, Blackhole):

  | Case | Before (plan solve every call) | After (cache hit) |
  |---|---|---|
  | unet_l0_3x3 | 23.97 ms | **0.122 ms** |
  | unet_l2_3x3 | 17.42 ms | **0.124 ms** |
  | unet_conv_in | 20.21 ms | **0.121 ms** |
  | vae_128_1024 | 98.10 ms | **0.123 ms** |

  Before, ~99% of the time was `create_program_descriptor` (the extent search, CB layout and the per-core argument
  table for 110 cores). Validate + geometry + 3 allocations were ~0.15 ms and `generic_op` ~0.16 ms. A hit now costs:
  the key ~10 µs, 3 allocations ~21 µs, the address patch ~3 µs, and `generic_op` ~75 µs. That last part is the
  C++ descriptor copy into the mesh descriptor, the cached-program runtime-arg copy and the enqueue of 110 cores × 3
  kernels; the memoized hash saves ~4 µs of it.
- **Device time** (no regression expected: same program; profiler, one fresh run each, µs before → after):
  unet_conv_in 350.8 → 357.0 (median of 3 each: +1.8 %, noise band), unet_l2_3x3 816.8 → 802.1, unet_l0_3x3
  1117.0 → 1126.8, vae_128_1024 10516.8 → 10501.1. All within ±2 %.
- **Accuracy achieved**: unchanged (same kernels and plans). Golden check passes on every repeated call in the new
  tests (relative RMS ≤ 0.0026, PCC ≥ 0.9999 on n-grouped 1280→1280 16×16, dilated 1280→1280, 64→96 20×24).
- **Golden test progress**: targeted slice 8 / 8 passed: test_prepared_weight_reused_across_call_sites (a weight
  shared by three call sites), nonaligned_45x77, opinfo_groups2, opinfo_dilated, unet_conv_in, unet_l2_3x3
  (n-grouped multicast), unet_up0_shortcut_1x1, unet_down0_s2. Full suite not re-run here (expected 24 passed /
  5 xfailed, unchanged).
- **Issues encountered**: (1) Finding (pre-existing, not this refinement): x (1,1280,16,16) with the
  1280→1280 3×3 weight at **stride 2** raises `RuntimeError: no window block extents fit the L1 budget (sharded / TILE
  input)` in `select_plan`. That is a SUPPORTED cell (strided, padded, aligned) with no golden case. The same weight at
  32×32 stride 2, dilation 2, or stride (1, 2) solves fine. The plan solve is untouched here, so the next
  generality / plan refinement should look at the TILE-input window extent search for small-H_out strided
  large-C cells. (2) `run_safe_pytest.sh`'s precompile pass runs every test body in-process before the real pass;
  its timings (~1 ms under NO_DISPATCH) are not measurements, and its failures are neutralized by the plugin.
  (3) The device-id part of the key makes the cache effectively per device open (a reopened device re-solves once).
- **Tests added**: `tests/ttnn/unit_tests/operations/aten_conv2d/test_aten_conv2d_plan_cache.py`:
  `test_repeated_call_host_time` (the four cases, ≤ 1 ms, every timed call a hit); `test_alternating_signatures_share_weight`
  (n-grouped multicast + bias vs dilated without bias, the same weight and x shape, alternated with fresh inputs held
  alive so every call has new addresses; both outputs golden-checked each round; one plan and one device program per
  signature); `test_same_layout_weight_reuses_plan` (a second weight of the same layout hits and is read at its own
  address); `test_validation_on_hit` (bias dtype, host x, groups, bool stride, deallocated weight still raise
  ValueError after the signature is cached). Mutation check: with `set_buffer_addresses` turned into a no-op, the
  alternating and same-layout tests fail (PCC ≈ 0). Probe `probes/probe_044.py` (the before / after host-time
  breakdown).

---

# Changelog (adopted history): conv2d_nhwc

## Refinement 4 — float32 to float32 accuracy
- Date: 2026-12-04
- What was done:
  - `float32` added to `SUPPORTED["dtype"]` (the whole rectangle: every shape facet, bias / no bias, both weight
    forms). Two precision modes of the one program (op_design.md §float32):
    - **default — the matrix unit** with float32 accumulation (the core's existing float32 path, byte-identical:
      TF32-grade operands, relative RMS ~1.5e-3). This follows the user's accuracy bar added to op_requirements.md on
      2026-12-04 while this refinement was in progress ("float32 at the default float32 tolerance: fp32 accumulation
      on the matrix unit is fine, no vector-unit path"; the golden suite moved to PCC ≥ 0.999 / relative RMS ≤ 0.01
      and the identity test to that row), which superseded the refinement's 2^-20 T / bit-exact goal.
    - **exact — `TT_CONV2D_FP32_SFPU=1`** (a `PLAN_ENVS` knob: the plan cache keys on it): the answer to the original
      goal, built and measured first: the K-block matmul on the SFPU (`kernels/conv2d_nhwc_sfpu_matmul.h`, compute
      `fp32_sfpu_unit`), modelled on tt-llk's triangle_solve: A read by the math RISC straight from the window
      `tilize_from_window` reads, splatted with two SFPLOADIs; the weight K-tiles `copy_tile`d into DEST
      (UnpackToDestFp32) and made row-oriented with SFPTRANSP; C row-oriented in DEST, one SFPMAD per (pixel row,
      k, output tile); spill / reload through the Float32 partials; the NCHW transposes and the window untilize made
      bit-exact by UnpackToDestFp32 on their input CBs. Every element within 2^-21.84 T, identity bit-exact.
  - Exact-mode performance (unet_l0_3x3, ms): 62.3 first build → 58.4 per-core weight reads instead of the R4
    multicast (its one-n-block cap left f32_k2880 on 32 of 110 cores: 6.06 → 2.53 ms) → 45.3 sequential k with the
    next A words prefetched → 40.7 math-RISC L1 data cache on for the A reads → 38.6 subblocks of up to 4 output tiles
    (full-sync DEST). The solve prices SFPU plans by subblock width (`SFPU_Q_COST`; vae_512_128 had taken
    `block_n` 1 subblocks: 135.7 → 41.0 ms with it and the one-batch fill ring).
  - Plan robustness (both dtypes, shared code; only when nothing else fits L1, so every plan that solved before is
    unchanged): a one-output-row window fallback in `_solve`, and the lean L1 profile (one-batch fill ring) for
    TILE-input plans in `select_plan`. They solve float32 (1, 1280, 16, 16) 3x3, (1, 640, 64, 64) 3x3 stride 2, and
    Refinement 3's bfloat16 finding (1, 1280, 16, 16) 1280→1280 3x3 stride 2. A window that still cannot fit is a
    `SupportRefusal` (NotImplementedError: torch-tt keeps its composite) instead of a RuntimeError.
  - Reused: the core's window regime, reader / writer, weight / partials / output CB protocols, the NCHW phases, the
    plan solve (one `fm.sfpu` profile). Added: the SFPU block op header, `fp32_sfpu_unit` + the window hook split into
    `before()` / `after()` (bfloat16 order unchanged), `_sfpu_applies` / `SFPU_*` knobs, the two fallbacks.
- Accuracy achieved (precision matrix: 14 shapes x 2 distributions per mode, 2026-12-04): default float32 PCC
  1.0000000 (≥ 0.99999995), relative RMS 1.08e-3 – 1.54e-3, worst |err| 2^-8.7 – 2^-13.3 T; exact float32 relative RMS
  4.5e-8 – 1.9e-6, worst 2^-21.84 – 2^-23.93 T; golden float32 cells (exact) 2^-21.6 – 2^-23.9 T, (default) relative
  RMS 0.0014 – 0.0015; identity bit-exact in the exact mode (0 of 2048 elements differ; the default mode: 2045 differ,
  within the new row). bfloat16 unchanged: relative RMS 0.00165 – 0.00178.
- Device time (profiler, chip 2, µs, one fresh run each):

  | Case | bfloat16 | float32 default (matrix unit) | float32 exact (SFPU) |
  |---|---|---|---|
  | unet_l0_3x3 (2,320,128,128) 3x3 | 1117.6 (R3 1126.8) | 4063 (3.6x) | 38533 (34x) |
  | vae_512_128 (1,512,128,128) 3x3 | 1572.3 (R1 1569–1573) | 3387 (2.2x) | 40816 (26x) |
  | f32_k2880 (1,320,32,32) 3x3 | 134.1 | 224.9 | 1441 |
  | unet_conv_in | 351.7 (R3 357.0) | — | — |

  The exact mode is bound by the math RISC's instruction issue, not the SFPU: ~5–6 MAC/cycle/core against ~12.8 for
  the SFPU's own instruction count (ablation: the two dynamic SFPLOADI words per splat are half the time). Next levers
  (not tried: the default mode is the one the bar asks for): a splat built in DEST by constant lane-broadcast
  instructions (replayable) on a row-broadcast weight layout, or the C^T orientation (a weight splat reused over a
  whole M-block of pixel vectors).
- Golden test progress: targeted slice 10 / 10 passed (opinfo_s2_p2_f32, opinfo_defaults_f32, f32_k2880,
  f32_s2_33x33, test_float32_identity_keeps_low_bits, nonaligned_45x77, unet_conv_in, unet_shortcut_1x1,
  opinfo_dilated, test_prepared_weight_reused_across_call_sites), in both float32 modes for the float32 items.
  Expected full suite: 29 / 29 (was 24 passed / 5 xfailed); not re-run here.
- Issues encountered: (1) The accuracy policy changed mid-refinement (above). (2) Finding: float32 at C_in ≈ 2560
  with a 3x3 kernel ((1, 2560, 8, 8); the SDXL 1920 / 2560-channel 32x32 concat inputs in float32) has no window that
  fits L1 in either mode (3 window rows x 2560 float32 channels ≈ 1 MB): a SupportRefusal now. Lever: channel-chunked
  windows (K order (chunk, tap)) or aliasing the NCHW phase CBs (512 KB in float32, dead during the core). No golden
  cell; recorded, not a follow-up (float32 is in SUPPORTED). (3) Profiling: the profiler's zone-source log lives under
  `$TT_METAL_HOME/generated/profiler/.logs`, shared with other clones' runs; a 16-bit zone-hash collision against a
  stale entry failed one bfloat16 profile run. `TT_METAL_PROFILER_DIR=$PWD/generated/profiler_r4` gives a private log.
  (4) `run_safe_pytest.sh` here has no `--no-py-zones`; plain `--profile` works.
- Tests added: `test_aten_conv2d_precision_matrix.py` (bf16 / fp32 / fp32_sfpu x 14 shapes x 2 distributions, the exact
  mode also at 2^-20 T; `test_float32_sfpu_identity_bit_exact`; `test_float32_wide_window_refused`) with
  `precision_matrix_results.md`; `bench_aten_conv2d.py` `BENCH_DTYPE` / any-label `BENCH_LABELS`; probes
  `probes/r4_fp32_probe.py` (the golden float32 items), `probes/r4_fp32_shapes_probe.py` (large-C / large-K float32).

## Refinement 5 — Speed up the remaining SDXL shapes
- Date: 2026-12-05
- What was done (perf; no SUPPORTED change; op_design.md "Refinement 5", l1_ledger.md NCHW rows):
  1. **bfloat16 at HiFi2** (`aten_conv2d_device.compute_kernel_config`, `BF16_MATH_FIDELITY`): the accuracy bar's
     bfloat16 standard. `PLAN_MATH_FIDELITY = HiFi4` keeps the extent solve's price, so every plan is unchanged
     (solving at HiFi2's price moved plans and measured mixed: cat640 2466 → 2286, vae_256_512 5467 → 5215, but
     vae_512_128 1474 → 1747, vae_512_256 5119 → 5376, vae_conv_out 6361 → 6785 µs trace). float32 keeps HiFi4.
  2. **Pixel-granular window-fill columns** (writer `fill_tiles_of`, NCHW entry, zeros padding): an edge
     tile-column reads only the rows of the pixels inside the window — whole face pairs (half tiles) where 16 rows
     are needed, else per-face face rows (a 3x3 block's 1-pixel halo: 2 × 32 B per channel tile instead of 2 KB). The
     xs read factor of a 32-wide block fell from 3× to 1.06× in columns; the unread rows untilize into the window
     row's spill margin. Half tiles first (vae_128_1024 9726 → 8271 µs trace), then face rows (7207 → 6757).
  3. **NCHW conversion reorganized in compute** (phases A / C; `nchw_phase_a` / `nchw_phase_c`): the reader lands a
     unit's 32 channel slices (A) / output-row scratch tiles (C) one whole read each; compute `untilize<32>` (A: row h
     = the channel × pixel block G_h) or `transpose_tile` + `pack_untilize_dest<1, 32>` at column block ho (C: page o
     = output channel o's rows) into `cb_phase_rm`, then `tilize<1>` per page (A: + `transpose_tile` via
     `cb_phase_g`); the writer writes whole tiles / half-tiles. A gather ablation had shown the 32 B local copies
     were ~35 % of phases A / C. unet_conv_in 334 → 257 µs, vae_512_256 4755 → 3660, unet_l0 981 → 849 (trace).
  4. **Dynamic conversion-unit dispenser**: a reader takes its next unit with an atomic increment (INCR_GET) of a
     per-phase counter semaphore on the grid-barrier core (`NCHW_TAKE_A/C_SEM_ID`) and passes the index to compute
     (`read_tile_value`, mailboxed to MATH / PACK) and the writer as token pages (`cb_phase_tok_c` / `_w`,
     `NCHW_UNIT_END`). Static round-robin had a 1.4–4× per-core spread with the core's grid position at equal unit
     counts; balanced now (unet_l0 phase A p50 130 / max 144 µs) but the span barely moved (158 → 146 µs): the
     phases are aggregate-DRAM-bound.
  5. **n-grouped multicast for one-row whole-N plans** (`NGROUP_MAX_WHOLE_N_BM = 1`): a whole-N multicast plan with
     `block_m_tiles = 1` (one injector, each weight tile used by one tile-row: delivery-bound at HiFi2) re-solves over
     the grouped + whole-N candidates. unet_l1 1207 → 915, cat960 1940 → 1518, up0_shortcut 429 → 378 µs (device,
     knob on / off, same session); every other plan unchanged. Letting the model choose for every plan picked grouped
     plans that measured slower (unet_l0 798 → 960, unet_down0_s2 445 → 512, unet_shortcut_1x1 189 → 245,
     vae_512_128 1048 → 1130, vae_512_256 3544 → 4351 µs trace).
  - Measured and parked at byte-identical defaults: `NCHW_IN_PAGES` 64 (vae_conv_out −3 %; the extra 64 KB pushed
    unet_l0 / vae_512_128 onto slower plans), `NCHW_OUT_GROUP` 8 (writer pops per 8 tiles: flat),
    `NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE` 0 / 2 (within noise), rowstream without its carve-out on vae_128_1024 (flat;
    inexpressible on vae_conv_out by 38 KB of L1). Ablation hooks used: `NCHW_SKIP_GATHER` (old gathers),
    `NCHW_SKIP_A_READS` / `_WRITES` (not kept in the kernels).
- Result (device kernel µs, profiler, chip 2 of bh-lb-14, one fresh run each, before = this run's Refinement 4 commit
  re-measured in the same session; SOL from op_requirements.md / the Phase 0 table):

  | Case | Before | After | Target | Phase 0 core best | Bound now (zones / ablation) |
  |---|---|---|---|---|---|
  | unet_conv_in | 357.7 | **245.1** | ≤ 134 | 134 | C ~127 (21 MB out: ys read + out write, ~330 GB/s), B ~94, A ~23 |
  | unet_conv_out | 604.1 | **357.2** | ≤ 200 | 460 | A ~148 (21 MB in, DRAM), B ~197 window-fill bound (N = 1 tile: fills + nine im2col panels per pixel) |
  | unet_l0_3x3 | 1116.4 | **800.4** | ≤ 620 | 625 | A ~146 + B ~545 (multicast lockstep, matmul at ~50 % of HiFi2 peak + fills) + C ~130; A / C DRAM-bound |
  | unet_down0_s2 | 666.7 | **438.7** | ≤ 250 | 305 | A ~151 (21 MB in), B ~252 on 88 cores (88 units), C ~38 |
  | unet_l1_3x3 | 1369.5 | **915.1** | ≤ 660 | 796 | B (5 n-groups, upc 4) + A ~60 + C ~67 |
  | unet_shortcut_1x1 | 240.7 | **178.3** | ≤ 78 | 78 | A ~51 + B ~56 + C ~71: the conversion is 2/3 of the call |
  | unet_up1_cat960_3x3 | 2194.9 | **1517.8** | ≤ 1000 | 1292 | B (5 n-groups, upc 6): compute + per-group window fills |
  | unet_up2_cat640_3x3 | 2606.5 | **1860.4** | ≤ 1250 | 1258 | B (bm 2 / bn 10, 64 K-blocks) + A / C (~42 MB each) |
  | vae_512_128 | 1571.8 | **1031.4** | ≤ 750 | 750 | B ~830 (upc 3 of 2.33 avg: lockstep imbalance), A ~136, C ~106 |
  | vae_512_256 | 5453.5 | **3509.0** | ≤ 3300 | 3325 | B (FPU floor ~1.0 ms at HiFi2) + A / C (~134 MB each) |
  | vae_256_512 | 5953.9 | **3751.7** | ≤ 3040 | 3039 | B + A / C (~134 MB each, DRAM) |
  | vae_128_1024 | 10318.5 | **6768.8** | ≤ 2700 | 2705 | DRAM: x, xs, ys, out cross ~2 GB at ~300 GB/s (A ~1.85 ms, B fill-read bound, C ~1.9 ms) |
  | vae_conv_out | 6680.0 | **4169.3** | ≤ 1200 | 1711 | A ~1.86 ms (536 MB, DRAM) + B ~2.3 ms window-fill bound (N = 1 tile) |
  | unet_l2_3x3 (R2) | 788.9 | **565.8** | ≤ 800 ✓ | 4750 | compute (HiFi2) + serialized A / fill / C |
  | unet_up0_cat1920_3x3 (R2) | 1156.8 | **780.5** | ≤ 1200 ✓ | 7052 | as L2 |
  | unet_up0_cat2560_3x3 (R2) | 2041.7 | **1720.8** | ≤ 1600 ✗ | 9529 | three window fills per core (ten groups re-read the activation) |
  | unet_up0_shortcut_1x1 (R2) | 541.4 | **378.4** | ≤ 200 ✗ | 291 | A ~86 + B ~260 (n-grouped now, 99 cores) + C ~34 |

  A re-run of the final tree (after the docs / `NCHW_OUT_GROUP` knob) measured every case within −2 … +5 % of the
  After column (unet_l0 783.6, unet_l1 958.6, vae_128_1024 6785.5, vae_conv_out 4201.7; unet_l1 ranged 915–959 over
  four runs). None of the R5 targets is met; every case is 26–38 % faster. Gap: the NCHW conversion still crosses DRAM twice more
  than the core's NHWC entry (A ~17–45 % of the call, C ~10–50 %); both are DRAM-bound (ablation, vae_conv_out phase
  A: reads alone ~225 GB/s — a unit's 32 channel reads share one bank — writes alone ~340 GB/s, both ~320 GB/s).
  Next levers (not done here: each is a new dataflow, beyond this refinement): the core reading NCHW directly with
  tall channel-chunked windows (the fill's untilize doing the transpose, whole half-tile reads per fill) to remove the
  xs round trip; the output transposed in the core's epilogue with a per-core NCHW staging of ≥ 16 output rows to
  remove the ys one; a split grid (a few converter cores ahead of / behind the multicast-lockstep core, per-band
  readiness flags); for the N = 1-tile convs (conv_out, vae_conv_out) a channel-major formulation that does not
  expand nine im2col panels per pixel.
- Accuracy achieved: bfloat16 at HiFi2 relative RMS 0.0033–0.0045, PCC ≥ 0.99999 (precision matrix, 14 shapes × 2
  distributions; was 0.0017 at HiFi4; bar 0.04); float32 default and exact modes unchanged (exact identity still
  bit-exact through the new conversion: UnpackToDestFp32 on `cb_phase_rm` / `cb_phase_g`, lossless tilizes).
- Golden test progress: targeted slice 23 / 23 passed (every SDXL UNet / VAE cell, the R2 cells, unet_l2_896x1152,
  nonaligned_45x77, f32_s2_33x33, opinfo_groups2 / dilated / defaults_f32); unit dir 122 / 122. Full suite not re-run
  (expected 29 / 29).
- Issues encountered: (1) trace-replay timings of the n-grouped cells jittered ±30 % between runs late in the session
  (unet_l2 590 – 1050 µs) while device kernel time stayed within ±2 %: device time is the number of record here.
  (2) float32 vae_512_128 (not a perf cell) moved to an 88-core plan with the smaller phase CBs: 3387 → 3479 µs
  (+2.7 %, noise band); float32 unet_l0 4063 → 3023, f32_k2880 225 → 122.
- Tests added: none new (the unit dir covers the reorganized phases: precision matrix incl. the exact-float32 identity,
  debug cases with non-aligned H / W / C, n-grouped plans); probes `probes/r5_zones.py` (per-zone breakdown of a
  profiled run) and `probes/r5_ops.py` (device kernel time per conv of a profiled bench run).

## Perf 1
- Date: 2026-12-05. aten_conv2d perf tournament, round 1 of 1 (perf-coordinator + six perf-part-optimizer subagents,
  chip 2 of bh-lb-14, Blackhole). Nothing added to SUPPORTED. Precision contract unchanged (bfloat16 HiFi2 / float32
  HiFi4, fp32_dest_acc_en, math_approx_mode, dst_full_sync_en, dtypes as before); every graduated change is
  bit-identical to the pre-tournament op.
- Focus shape: `unet_l2_3x3` (PERF FOCUS 1 of 4: x (2,1280,32,32), 1280 → 1280 3x3, padding 1, bias, bfloat16, TILE
  DRAM interleaved; goal FPU utilization ≥ 0.5). Plan: window, bm 3 / bn 8 / bk 10, 37 K-blocks, n-grouped weight
  multicast (5 bands × 22 cores, rotating injector, depth 2), one unit per core on 110 cores, NCHW phases A / C.

### Measured breakdown (pre-tournament op, HEAD 5b12e4ace4c; device kernel µs)
Whole-op numbers drift ~±8 % between sessions (585.0 / 600.2 / 544.0 for the same program), so every comparison below
is same-session. Zones (`r5_zones.py`) + new permanent zones `reader_init_window_zero` / `reader_init_bias`:

| Stage | Time | Measured how |
|---|---|---|
| reader prologue: NCHW bias staging | p50 30.5 / max 35.9 per core, **before** phase A (phase A's first read at 24.9) | zone `reader_init_bias` |
| phase A (x → xs) | ~32 (25 → 57), DRAM ~325 GB/s once running | zones `*_nchw_in` |
| grid barrier | → ~60 | `writer_nchw_barrier` |
| phase B stage-0 window fill | ~135 (60 → 195), ends at ~195 in every variant with fill reads on | `compute_untilize_fill` |
| phase B matmul | ~355 (195 → 550) | `compute_unit` |
| phase C (ys → out) | ~35–45 tail | zones `*_nchw_out` |

Cumulative ablation (switches `ABL_NO_W_DRAM` / `ABL_NO_W_MCAST_DATA` / `ABL_NO_TILIZE` / `ABL_NO_FILL_READS` +
the matmul helper's `SKIP_COMPUTE`, driver `tests/.../perf_experiments/test_ablation.py`, one session): full 600.2;
matmul off 517.7 → + tilize off 530.0 → + weight DRAM off 368.4 → + multicast payload off 315.0 → + fill reads off
179.1 (phase B skeleton ≈ 85). Alone: fill reads off 419.5 (**−181**), weight DRAM off 529.0 (−71), weight delivery off
515.0 (−85), tilize off 562.4 (−38); delivery + fill off (compute alone) 382.8 (phase B compute ≈ 293 vs the HiFi2
matmul floor ≈ 205).
Ranked headroom: (1) window-fill DRAM reads — 5× redundant across the n-groups (44 MB; unique bytes ≈ 9 MB);
(2) weight delivery; (3) phase B compute (≈ 88 µs over the floor); (4) the 25–36 µs serial prologue; (5) phases A / C
(DRAM-bound, near the DRAM cap). DM ceiling: Step-4b DRAM arithmetic (the `noc_estimate` CLI is not built in this
checkout): ~69 MB of unavoidable DRAM traffic through the NCHW entry (~200 µs at 350 GB/s) against ~105 MB actual.

### Portfolio and verdicts (each subagent: its own perf_experiments/<slug>/, same-session A/B vs HEAD, golden-checked)

| Idea (tier) | Verdict | Focus before → after (µs, same session) | Domain / notes |
|---|---|---|---|
| `fill_share` (T3): one DRAM read per m-block, NoC all-gather among the group | **WIN, graduated** | 593.2 → 452.9 (share_v2; v1 455.1 flat vs v2) | every n-grouped TILE-input window plan: cat1920 781.8 → 654.0, cat2560 1697.0 → 1325.5, unet_l1 1016.6 → 769.0, cat960 1502.7 → 1272.6, up0_shortcut_1x1 378.5 → 306.2; no exceptions |
| `weight_delivery` (T2): diagnosis + levers | **WIN (stagger 2), graduated** | 587.2 → 520.4 (fill reads stubbed 418.6 → 388.6) | n-grouped: unet_l1 −4.2 %, cat960 −3.6 %, up0_shortcut −4.9 %, cat1920 / cat2560 flat; whole-N identical. NULL / REGRESSION options: `WEIGHT_MCAST_PREFETCH=1` (no gain), lookahead depth 2 (regression with fills stubbed), K-row-major weight reads (regression), depth 3 (flat once staggered), offset 11 (same column: no gain) |
| `prologue` (T1): bias staging + weight preload in phase A | **bias: WIN, graduated; preload: NULL** | first matmul start 195.5–199.0 → 173.4–178.7 over 19 runs (totals within the ±7 % noise) | bias: every NCHW call with bias (multi-band keeps the element loop, deferred); preload: correct everywhere, gains nothing (the first matmul waits on the first fill) |
| `l1_alias` (T3): phase CBs inside the weight CB | **domain WIN, graduated; focus FLAT** | 579.1 → 578.4 (re-solve keeps the plan); forced uses all slower: depth 3 +3.9 %, 2-/3-block fill ring +8 / +15 %, bk14 +34 % (pricing: 224 KB weight steps bound the loop), bk20 / bn4 +27 % | unet_l1 916.9 → 654.5, cat960 1549.8 → 1290.6, float32 unet_l2 3019.2 → 2609.1, unet_l0 793.2 → 732.4, down0_s2 −6.5 %, cat2560 1711.9 → 1611.2, cat1920 −2.2 %, vae_512_128 −0.4 %, vae_256_512 +2.3 % (in the band) |
| `fill_pipeline` (T2): chunk-major progressive first fill, sub-block ring, K reorder, drain, band rotation | **WIN on HEAD, not graduated (superseded by fill_share)** | 593.0 → 492.6 (recommended `korder_drain_rot`, −16.9 %); chunk-only 527.0 | with a ~5× cheaper fill (fill_share stand-in) the gain falls to 0–80 µs against a bimodal baseline; overlaps fill_share's stage; +12–15 KB compute text, 5.3 KB over the kernel config buffer under `--dev`. Round-2 candidate on top of fill_share |
| `kblock_compute` (T2): own K-block loop, paired tilize, lazy partial drain | **compute-only WIN, whole-op FLAT, not graduated** | compute-only 389.5 → 374.9 / 384.3 → 372.2 (−3.1…−3.7 %); full config within noise | matmul itself 34.3 cycles / tile-MAC (93 % of the HiFi2 floor); tilize ~30 µs (14 work + 16 transitions); needs +2·bm·bk tiles of L1 (60 KB on the focus: did not fit before l1_alias; ~230 KB free now). Raw bypass of `matmul_block` (re-init after every hook, per-K-block partial drain). Round-2 candidate now that phase B is compute-bound |

Not floated (recorded): phase C fused into the core's epilogue (32 B DRAM row writes, ≤ ~15–20 µs, high complexity);
deduplicating the A tilize across vertical taps (≤ ~17 µs, needs an in0-indexed raw matmul).

### What graduated (commits 6adca858689, 52fe1ab826a, 69378ac1ec0, 51b95038812)
- **Bias staging** (reader `stage_bias`): replaces the old staging; the element loop survives only where it has meaning
  (several bands: a band's columns start mid-tile). No carve-out.
- **Injector stagger** (reader `w_round0`, host `WEIGHT_MCAST_N_GROUP_STAGGER = 2`, `_ngroup_stagger`): every n-grouped
  rotating plan; offset 0 where there is one ring (single-group plans: nothing to stagger). No carve-out.
- **Shared window fill** (writer `fill_share`, host `FILL_SHARE_READY/DATA_SEM_ID`, writer RT 9..): every n-grouped
  TILE-input window plan — the only plans where two cores read one window (nothing to share elsewhere: a feasibility
  condition, not a carve-out); the first-fill split is off there (it re-divides the same reads).
- **Phase-CB aliasing** (host `_alias_phase` / `PHASE_ALIAS`, `kernels/l1_alias.hpp`, `cb_phase_go`): every NCHW-entry
  plan; the solve budgets the aliased layout everywhere. No carve-out.
- Instrumentation extended: `reader_init_window_zero`, `reader_init_bias`, `reader_alias_go`, `share_ready`,
  `share_ready_wait`, `share_data` (all `MaybeDeviceZoneScope`, permanent).
- Code replaced and deleted: the pre-phase-A bias staging; the per-core fill reads on n-grouped plans (the general
  per-core path stays for every plan without sharing); the phase CBs' own allocations.

### Whole op and guard set (frozen pre-tournament op vs the live op, same session, device kernel µs)
Driver `tests/.../perf_experiments/test_head_vs_live.py` (the pre-tournament op copied to
`perf_experiments/head_baseline/aten_conv2d_head`, alternating head / live). bfloat16 unless noted; medians of 2
(session 1) / 3 (session 2):

| Cell (kernel path) | Before | After | Δ |
|---|---|---|---|
| **unet_l2_3x3** (n-grouped, focus) | 569.1 / 596.5 | **403.1 / 403.5** | **−29.2 % / −32.4 %** |
| unet_up0_cat1920_3x3 (n-grouped) | 786.3 | 582.4 | −25.9 % |
| unet_up0_cat2560_3x3 (n-grouped, upc 3) | 1719.8 | 1178.8 | −31.5 % |
| unet_up0_shortcut_1x1 (n-grouped 1x1, idle cores) | 374.3 | 261.7 | −30.1 % |
| unet_l1_3x3 (grouped → whole-N re-solve) | 956.6 | 643.9 | −32.7 % |
| unet_up1_cat960_3x3 (n-grouped) | 1517.3 | 959.2 | −36.8 % |
| unet_l2_896x1152 (n-grouped, non-aligned planes) | 1469.2 | 1123.0 | −23.6 % |
| unet_l0_3x3 (whole-N multicast) | 792.6 | 733.2 | −7.5 % |
| unet_down0_s2 (strided) | 441.0 | 410.2 | −7.0 % |
| unet_up2_cat640_3x3 | 1867.8 | 1678.5 | −10.1 % |
| unet_shortcut_1x1 (pointwise) | 177.8 | 178.3 | flat |
| unet_conv_in (unaligned C_in) | 248.2 | 239.9 | −3.3 % |
| unet_conv_out (N = 1 tile) | 350.9 | 344.7 | flat |
| nonaligned_45x77 | 38.7 | 37.7 | flat |
| vae_512_128 | 1041.8 | 1029.2 | flat |
| vae_512_256 | 3492.0 | 3506.8 | flat |
| vae_256_512 | 3733.2 / 3740.5 | 3787.9 / 3814.3 | +1.5 % / +2.0 % (inside the 2–3 % band: no carve-out; the re-solve's bm 3 → 5, a pricing note) |
| vae_128_1024 (DRAM-bound) | 6777.2 | 6676.7 | −1.5 % |
| vae_conv_out (resident weights) | 4186.2 | 4204.3 | flat |
| f32_k2880 (float32) | 120.6 / 122.2 | 92.4 / 91.9 | −23.4 % / −24.8 % |
| unet_l2_3x3 float32 (not a golden case) | 3002.5 | 2046.6 | −31.8 % |
| unet_l0_3x3 float32 (not a golden case) | 3012.9 | 1656.1 | −45.0 % |

No material regression on any supported cell measured. Golden suite 29 / 29 on every intermediate tree; unit dir
`tests/ttnn/unit_tests/operations/aten_conv2d/` 122 / 122 (incl. the exact-float32 SFPU identity and the
wide-window float32 refusal, still refused). Focus FPU utilization: 205 µs HiFi2 floor / 403 µs ≈ 0.51 (goal 0.5).

### Remaining headroom on the focus (after: 401.9 µs)
Zones: phase A 1.4 → ~36 (no prologue in front any more), barrier → ~41, stage-0 fill → ~79 (was ~195), matmul
→ ~350, phase C tail ~50. Ablation (same session): matmul off −51, tilize off −27, fill reads off −12, weight delivery
off −2, all phase-B payloads off 182.8. Phase B is compute-bound; next: the per-K-block compute (`kblock_compute`, now
expressible), phases A + C (~86 µs, 21 % of the call: the core reading NCHW directly / epilogue NCHW writes), and
re-fitting the solve's cost model (it still charges n-grouped plans the activation re-reads fill_share removed, and
its lockstep model was fitted with the rings in phase).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `dataflow_kernel_lib::McastArgs` / `ttnn.Mcast` (mcast helper) | capability | multicasts to ONE rectangle per channel and has no peer all-gather (n senders × n receivers into a CB slot with a per-block READY / DATA handshake); a fill group's cores sit `group_rows` apart in one grid column, interleaved with the other groups' cores, so no rectangle reaches exactly them | inexpressible (per-core DRAM fill reads: 593237) | 452892 | `kernels/conv2d_nhwc_writer.cpp:265` (setup :240) |
| no helper covers this (CB family: a `CircularBuffer` re-base / alias API) | capability | no API to re-point a CB index at an offset inside another CB's allocation with its own ring size; the host can only attach extra indices to a shared allocation, whose interface then spans the whole buffer from its base, so the fields (rd / wr ptr, size, limit, num_pages, in `cb_addr_shift` units per RISC) are written by hand | inexpressible (separate allocations: focus 579.1, unet_l1 916.9) | focus 578.4 (flat), unet_l1 654.5 | `kernels/l1_alias.hpp:26` (called from reader / writer / compute at kernel start) |

### Summary
All six ideas measured; 4 graduated (fill_share, injector stagger, bias staging, phase-CB aliasing), 1 superseded
(fill_pipeline), 1 conditional / flat end-to-end (kblock_compute), 1 sub-part null (weight preload). unet_l2_3x3
569–597 → 403 µs (−29…−32 %), every n-grouped cell −24…−37 %, float32 −24…−45 %, no regression beyond the noise band.
Artifacts: `ttnn/ttnn/operations/aten_conv2d/perf_experiments/{fill_share,weight_delivery,prologue,l1_alias,
fill_pipeline,kblock_compute,head_baseline}/`, drivers under `tests/ttnn/unit_tests/operations/aten_conv2d/
perf_experiments/`, trace in `agent_logs/perf-coordinator_breadcrumbs.jsonl`.

## Refinement 6 — Wrong values on small planes with wide channels (found after the run, by the by-hand sweep)
- Date: 2026-12-05
- What was done (correctness; no SUPPORTED change; the six cells were already supported and failing):
  1. **The plan.** These calls (14x14 / 13x13 / 7x7, C 256–640, bfloat16) take the partial-grid whole-N weight
     multicast plan (`WEIGHT_MCAST_PARTIAL_GRID`: fewer m-blocks than cores, e.g. 14x14 3x3: bm 2 / bn 16 / bk 8, 7
     units on a 7x1 work grid; 7x7 batch 2: 4 cores). Turning that knob off (the plan flips to an 88-core n-grouped
     plan) gave PCC 1.0000. That pointed at the plan's few cores, not at the multicast itself.
  2. **Where it went wrong.** Reading the NHWC scratch `xs` back (probe `r6_xs_probe.py`): phase A was wrong at image
     rows 2, 3, 10, 11 of channel tiles 7–13 (14x14), i.e. each core's second conversion unit (7 cores, units taken
     tc-fastest), and nothing else; `ys` and the output only carried it forward (3x3: output rows 1–4, 9–12).
  3. **Why.** Compute's batched transpose (`nchw_transpose_stream`, Refinement 5) waits for up to 4 tiles of
     `cb_phase_g` (an 8-page ring) and calls `transpose_tile(cb_phase_g, d, d)` / `pack_tile(d, cb_phase_out)` for
     d = 0..3. Both address tile d linearly from the CB pointer and never wrap at the ring end (the LLK's
     `llk_unpack_A` / `get_output_tile_address`). A unit moves `nchw_unit_rows` tiles through the ring, 14 for H = 14, so
     a core's second unit starts at page 6. Its first batch then covers pages 6, 7, 8, 9, and pages 8 and 9 are past
     the CB (rows 2, 3; rows 10, 11 likewise; 13 rows: start page 5, row 3 / 11). With the phase CBs aliased into the
     weight CB (Perf 1) the overrun reads stale weight-CB L1 (PCC 0.13–0.97, varying with what the previous program
     left there). Before the aliasing it read whatever CB followed (consistent with the lead's history: non-finite
     outputs from Refinement 5's commit on). The SDXL shapes never
     hit it: their units carry 16 or 32 rows (a multiple of the ring), and the 88-core plans give each core one unit.
  4. **Fix** (`kernels/conv2d_nhwc_compute.cpp nchw_transpose_stream`): each batch is cut at the nearer ring end of
     `cb_phase_g` and `cb_phase_out` (software ring positions, the same on every TRISC: MATH has no CB interface; ring
     sizes from the CT args `nchw_g_tiles` / `nchw_out_ring`, i.e. `NCHW_G_TILES` / `NCHW_RING_TILES`). Where a unit's rows
     are a multiple of the batch the cut never binds: the same tiles and batches as before.
  5. **Audit (x's tile padding, other rings).** Phase C touches `cb_phase_in` one tile at a time, its 16·k-row pushes
     divide the 32-page ring, and the reader and writer index both phase rings with wrapped counters. x's padding rows
     are never tilized into xs, and its padding columns become xs's tile padding (pixels w ≥ W), which reach only
     padding pixel rows of A. The output's tile padding is zeroed in phase C. The whole sweep and the golden cells run
     with x's tile padding NaN-poisoned: no non-finite value anywhere.
- Accuracy achieved (bfloat16, HiFi2, probe `r6_knob_probe.py`, randn, zero and NaN padding identical): PCC 0.99999–
  1.00000, relative RMS 0.0031–0.0044 on (1,512,14,14) 3x3 / 1x1, (1,256,14,14) 3x3, (2,512,7,7) 3x3, (1,384,13,13)
  3x3, (1,256,28,28) 3x3 stride 2. `xs` bit-exact against x permuted to NHWC.
- Golden test progress: the six `small_plane_*` cells 18/18 (three runs each, NaN-poisoned padding); a golden slice of
  the odd / small cells + numerics tests 18/18. By-hand sweep (`tests/sweeps/test_aten_conv2d_sweep.py`, 202 cases):
  198 passed, 4 refused (float32 3x3 with C_in 2560 / 1920: "no window block extents fit the L1 budget", the
  one-output-row window of 3 rows x C_in float32 channels does not fit), 0 failed.
- Perf (device µs, profiler, chip 2, the 17 SDXL perf cells, one run each, pre-fix kernel → fix): all within ±1.6 %
  (noise), e.g. unet_l2_3x3 402.6 → 402.1, unet_l0_3x3 746.8 → 741.3, vae_128_1024 6690.9 → 6669.4, vae_conv_out
  4229.6 → 4160.8, unet_shortcut_1x1 176.1 → 178.7.
- Issues encountered / findings:
  - **Perf finding (not acted on: plan selection is a cost-model change outside this correctness refinement).** The
    partial-grid multicast plan these cells take runs on 4–7 cores and measured 1.8–4.1× slower than the plan the
    solve picks without it (`WEIGHT_MCAST_PARTIAL_GRID = 0`: the n-grouped plan on 88 cores): small_plane_512_14x14
    195.1 vs 69.8 µs, small_plane_256_14x14 70.7 vs 40.0, small_plane_1x1_14x14 68.6 vs 39.0, small_plane_7x7_b2 388.1 vs
    94.4, small_plane_384_13x13 130.3 vs 52.5, small_plane_s2_to_14x14 125.8 vs 51.6. Lever: let partial-grid plans
    (units < cores) also price the n-grouped candidates (as `NGROUP_MAX_WHOLE_N_BM` does for one-row plans), then
    check the other partial-grid cells of the sweep (grouped / depthwise / small-M) for regressions.
  - Pre-existing, unchanged by this refinement: 6 failures in `tests/ttnn/unit_tests/operations/aten_conv2d/
    perf_experiments/` (Perf 1's non-graduated forked-kernel variants on unet_l2_3x3: fill_pipeline fork_base /
    cand_chunk / cand_korder, fill_share share_v2, prologue fast_defer_wpre, weight_delivery fork). They fail the same
    with the pre-fix kernel: the forks predate later graduated host changes (e.g. the phase-CB aliasing). All other
    unit tests pass (157 + the new file).
  - `PHASE_ALIAS = 0` (the parked l1_alias knob) gave PCC 0 on 14x14 C 512 in the knob probe. Not investigated (not
    this refinement's path); a live knob that no longer reproduces its default's output should be checked before anyone
    turns it.
- Tests added: `tests/ttnn/unit_tests/operations/aten_conv2d/test_aten_conv2d_small_plane.py` (three shapes, rows per
  unit 14 / 13 / 7, two calls each, NaN-poisoned x padding; all three fail on the pre-fix kernel, one at 5e18).
  Probes: `tests/ttnn/unit_tests/operations/aten_conv2d/probes/r6_{knob,xs,errmap}_probe.py`.

## Refinement 7 — Dilated convolutions whose window does not fit L1 (Panoptic-DeepLab's ASPP and res5)
- Date: 2026-12-07
- What was done (capability + perf; no SUPPORTED change: `dilation_mode: dilated` was already in SUPPORTED, these calls
  were a `SupportRefusal` from the plan solve). Reused: the TILE-input `untilize_into_window` / `tilize_from_window`
  window path, the multicast / n-grouped solve, every CB. Added: two window modes, tried only when the dense solve
  returns nothing (`select_plan` → `_solve_dilated_fallback`), so every plan that solved before is unchanged:
  1. **Sparse window rows** (`Formats.win_sparse`, CT `win_d_h`). Tap row i of output row r reads window row
     `r·s_h + i·win_d_h`, `win_d_h = min(d_h, (bh − 1)·s_h + 1)`: the window holds the k_h runs of rows the taps read
     (3 rows for a one-row block instead of 2d + 1). One map, `conv2d_nhwc_common.hpp win_row_off` (window row → image
     row), in every fill walk (the reader's zero slots, the writer's tile reads, compute's untilize into the window);
     `fill_tiles` counts the in-image rows; the tilize-from-window slot and the progressive-fill stages use `win_d_h`.
  2. **Channel-chunked windows, K order (chunk, tap)** (`Formats.win_chunk`, CT `chunk_major` / `win_slot`). A window
     slot holds `win_chunk` channel tiles (a divisor of tap_tiles); main K-block kb = chunk · num_tap_groups + tap group
     (`kblock_pos`, the one decode for weights, tilize and inner dim); the reader refills the window at each chunk's
     first K-block, compute releases it at the chunk's last K-block and untilizes the next chunk's fill (lookahead), the
     writer reads a unit's later chunks before the next unit's first (channel tile `chunk · in_ct_block`). A K-block is
     1..9 taps of one chunk. The solve tries every divisor chunk (sparse rows on) and keeps the lowest modelled cost.
  Not applied with them: whole-K, rowstream, the weight pipeline, the SFPU path, progressive fills on chunk-major plans.
  Sparse window columns were not built: at `bw ≥ 32 > d` the column runs overlap into one (nothing to save here).
  `TT_CONV2D_NHWC_WIN_FALLBACK=sparse|chunk|chunk=N` (a `PLAN_ENVS` knob) forces a mode where the dense plan fits.
  `CHUNK_FILL_COST` (per extra fill) calibrated to 0 by a forced-chunk sweep (below).
- Plans: pdl_res5_d8 sparse rows, bh 1 / bw 64 / bn 6 / bk 32 (2 taps), 3 n-groups, 96 units on 99 cores;
  pdl_aspp_d6 / d12 / d18 sparse rows + 4-tile chunks, bh 1 / bw 64 / bn 3-4 / bk 36 (9 taps x 4 tiles), n-grouped, one
  unit per core, 17 K-blocks (16 chunks + bias), two window pages.
- Accuracy achieved (bfloat16, HiFi2): PCC 0.99999–1.00000, relative RMS 0.0029–0.0044 on pdl_aspp_d6 / d12 / d18,
  pdl_res5_d8 (and unchanged d1 / d4: 0.0033 / 0.0044).
- Device kernel time (µs, profiler, chip 0, one fresh run each): pdl_aspp_d6 refused → 269, **pdl_aspp_d12 refused →
  297 (0.09x pdl_aspp_d1's 3173; target ≤ 1.3x)**, pdl_aspp_d18 refused → 307, **pdl_res5_d8 refused → 122 (0.68x
  pdl_res5_d4's 180; target ≤ 1.5x)**. Forced-chunk sweep (µs, chunk tiles 1 / 2 / 4 / 8 / 16 / 32): d6 461 / 297 /
  269 / 299 / 301 / 310, d12 458 / 302 / 295 / 321 / 333 / 302, d18 — / 369 / 310 / 287 / 311 / 483. The modelled
  costs of chunks 4..32 tie within 0.5 %; with `CHUNK_FILL_COST = 50` the solve picked 32 / 8 / 8 (310 / 321 / 287), at 0
  it picks 4 for all three (269 / 297 / 307: −4.6 % summed, d18 +7 % vs its 8-tile chunk).
- No perf regression: the 17 SDXL perf cells, pre-R7 kernels / descriptor (the lead's commit) vs R7, same session, one
  run each: all within −1.9 … +0.9 % except vae_conv_out +2.4 % on one run; re-measured 3x each: medians 4169 vs 4212
  (+1.0 %, noise). Plans and CT values of every pre-existing plan are unchanged (fallback-only modes).
- Golden test progress: the six pdl cells 6/6 (+ unet_l2_3x3, unet_l0_3x3, small_plane_512_14x14 in the slice: 9/9).
  By-hand sweep (`tests/sweeps/test_aten_conv2d_sweep.py`, 202 cases): **202 passed, 0 refused** (Refinement 6: 198 + 4
  refused — float32 3x3 on C_in 2560 / 1920 now run chunk-major: unet cat2560 / cat1920 in float32 1333 / 1020 µs).
  Determinism: each of the four new cells bit-identical over 10 calls, the output / scratch DRAM pre-filled with a
  different junk value (NaN, ±3e38, ±inf, ...) before each call (the junk tensors verified to sit at the op's addresses).
  Unit regression slice (test_aten_conv2d / _ngroup / _small_plane / _debug / _plan_cache): 19/19.
- Issues encountered: none blocking. The kernels compiled and ran correctly on the first build.
- Findings (not acted on: the refinement keeps every plan that solves today unchanged):
  - forced onto the new modes, the undilated references are much faster: pdl_aspp_d1 3173 → 309 µs (chunk-major,
    10.3x: the dense plan fits only at bm 1 / bn 1 / bk 1 next to a 2048-channel window), pdl_res5_d4 180 → 123 µs
    (sparse rows, 1.47x). Lever: price the sparse / chunked candidates against the dense plan in the regular solve (the
    cost model would pick them where they win), then re-check the SDXL cells (cat2560 / cat1920 bfloat16 are the
    likeliest beneficiaries: their dense windows take most of L1).
  - the chunk choice is a modelled near-tie with a ±10 % measured spread (d18 prefers 8-tile chunks, d6 / d12 4-tile);
    a per-chunk breakdown (fill-share rounds per block, untilize block width, window depth) would say which term the
    model is missing.
- Tests added: `tests/ttnn/unit_tests/operations/aten_conv2d/test_aten_conv2d_dilated.py` — `test_pdl_deterministic`
  (the four cells: CPU-reference check, then 10 calls bit-identical over junk-filled DRAM), `test_forced_fallback` (7
  shapes through the forced modes: 2-row sparse blocks with a ragged last block and W = 16, stride 2, batch 2 with 2
  units per core, chunks 1 / 2 / 4 with and without a bias, W = 50, NaN-poisoned x padding, two calls each).

## Phase 0 — Core Implementation
- **Date**: 2026-11-26
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). One `generic_op` dispatch per call:
  - on-device sliding-window gather (R1 window cache with bank-run DRAM staging; R2 direct gather);
  - tilize, as the matmul's `PreKBlockFn`;
  - K-blocked `matmul_block`, with bias folded in as one extra K-block;
  - `reblock_and_untilize` into row-major output.

  Work is split over the full grid as flat `(m_block, band, n_block)` units. The host extent solve is a cost model over the L1-feasible `(block_m, block_n, block_k)`.
- **SUPPORTED at Phase 0**:
  - dtype / weight_dtype / output_dtype = [float32, bfloat16]; layout / output_layout = [ROW_MAJOR]; memory_layout = [INTERLEAVED (DRAM)]
  - fp32_dest_acc_en = [True, False]; bias_mode = [with_bias, no_bias]; padding_mode = [zeros]; activation = [none]
  - every value of channel_alignment / kernel_mode / stride_mode / groups_mode / dilation_mode
  - EXCLUSION: float32 + fp32_dest_acc_en=False
- **Accuracy achieved**: measured on 4 shapes × 3 configs by `test_conv2d_nhwc_precision_baseline.py`, after the verifier fix.

  | Config | PCC | max_abs_err | rel-RMS | ratio median |
  |--------|-----|-------------|---------|--------------|
  | bf16, fp32 DEST, HiFi4 | ≥ 0.999999 | ≤ 0.51 | 0.0017 | 1.000 |
  | fp32, fp32 DEST, HiFi4 | 1.000000 | ≤ 0.22 | 0.0012 (= stock ttnn.matmul) | 0.999 |
  | bf16, bf16 DEST, HiFi2 | ≥ 0.9998 | ≤ 6.6 | ≤ 0.026 | ≤ 1.017 |

  The bf16-DEST row is identical to stock ttnn.matmul and is a hardware property.
- **Golden suite at Phase 0**: 11 / 11 in-scope cells pass. 36 xfail_expected; 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode (`verifier_report.json`). All 16 numerics regression tests pass.
- **Issues encountered** (verifier fixes):
  1. **Precision bug fixed.** With fp32 DEST, the spilled fp32 partials were reloaded through SrcA, which truncated the running K-sum to TF32 on every K-block. `cb_matmul_partials` is now tagged `UnpackToDestFp32`. fp32 rel-RMS went from 0.003–0.005 to 0.0012, and golden conv-023 from 0.0218 to 0.0011. Cost: 3–19% device time on the many-K-block cells (conv-025 crossed its bar). This is filed as perf Refinement 3, whose lever is packer L1 accumulation.
  2. DRY: CB sizes now come from a single `_cb_layout()`, read by both the extent solve and the CB allocation. Default-literal parameters were removed.
  3. The reader's im2col gather now reserves, barriers and pushes once per K-block instead of once per panel. Device-time effect: noise.
  4. `l1_ledger.md` corrected (`cb_fill_constants` size; partials unpack mode; K-block push granularity).
  5. Open, unreproduced: two sporadic corruptions seen once each by the implementer. A stress probe is kept.
- **Tests added**: test_conv2d_nhwc.py (acceptance, 54), test_conv2d_nhwc_debug.py (18), test_conv2d_nhwc_precision_baseline.py (12, verifier), stress_conv2d_nhwc_debug.py (manual stress probe).

## Refinement 1 — Channel-sliced shard placements: BLOCK_SHARDED + WIDTH_SHARDED
- **Date**: 2026-11-26
- **What was done**: Added `BLOCK_SHARDED` and `WIDTH_SHARDED` to `SUPPORTED["memory_layout"]`. Both consume the activation from its L1 shards. Reused the R1 window path end to end: tilize, matmul_block, reblock_untilize, weight reads and the writer are unchanged. What changed:
  - **Window fill = row gather (R8 / R9 option A).** On a sharded input the window fill assembles each slot's band channels from the shard-grid channel slices.
    - The own slice is read in place from `cb_input_shard`, built with `ttnn.cb_descriptor_from_sharded_tensor` (zero-copy over the core's shard).
    - Other slices are remote L1 reads through the sharded `TensorAccessor`.
    - Halo pixels at pixel-band (grid-row) boundaries come through the same path. The input is immutable during the op, so there are no semaphores.
  - **Gather is pulled, not multicast.** Each core pulls the slices instead of each core pushing its own slice with a row multicast. Two reasons:
    1. Window halos cross grid rows, which a pure row multicast does not cover.
    2. A push-side full-C_in band buffer (1.26 MB on conv-028) cannot fit L1. Pulling into the window bounds residency by the existing extent solve.

    The NoC bytes are the same either way.
  - **Read order.** Per shard run, the per-slice source base is resolved once and reads step by the page stride. Order is pixel-outer / slice-inner, so consecutive reads hit different source cores. Measured on conv-028's geometry:

    | Read order | BLOCK | WIDTH |
    |---|---|---|
    | per-read accessor walk | 990 µs | 1305 µs |
    | slice-outer stateful reads | 927 µs | 1717 µs (source-core hot spot) |
    | **pixel-outer, hoisted bases** | **933 µs** | **1209 µs** |
    | interleaved DRAM, same shape | 890 µs | — |

  - **Sharded inputs always take R1.** No DRAM staging CB is allocated for them.
  - **Work split.** Units are split flat over the full compute grid. The golden WIDTH shard grids are 4–6 cores, and (num_slices−1)/num_slices of every window is remote anyway, so filling the machine wins over shard-grid locality. With h-fastest m-block order the split still lands roughly band-aligned on the BLOCK rows.
  - **Geometry.** `conv_geometry()` now carries `sharded`. `gather_align` was already `get_l1_alignment()` for sharded inputs, so `prepare_*` follow automatically through the single geometry source.
  - **validate().** Interleaved inputs must be DRAM. Sharded inputs must be L1 with a ROW_MAJOR shard orientation.
- **Accuracy achieved** (HiFi4, fp32 DEST):

  | Shape | Placement | Precision | PCC | rel-RMS |
  |---|---|---|---|---|
  | conv-028 (1,128,128,384)→384, bias | BLOCK | bf16 in, fp32 out | 1.000000 | 0.00031 |
  | conv-042 geometry (d=4), bf16 weights | WIDTH | bf16 | 0.999998 | 0.0017 |
  | 3×3 halo (1,16,32,64), bias | BLOCK | fp32 | 1.000000 | 0.0012 |
  | depthwise (1,10,10,64) | WIDTH | bf16 | 0.999999 | 0.0017 |
- **Golden test progress**:
  - conv2d-028 (BLOCK) now passes.
  - The other BLOCK / WIDTH cells (014–017, 021, 039, 041, 042, 045, 046) stay `xfail_expected` on axes owned by Refinements 2 / 4: bf8 / bf4 weights, TILE layout, relu, padding modes.
  - The golden BLOCK/WIDTH slice: 1 passed, 10 xfailed. test_regression.py: 16/16.
- **Issues encountered**:
  - WIDTH sharding through `auto_shard_config` uses many cores (48 slices of 8 channels for C_in = 384), so the fill does many 16 B reads. On conv-028's shape WIDTH costs 1.36× the interleaved path; BLOCK costs 1.05×. The golden WIDTH cells have 4–6 slices. Option B (partials + reduce-scatter) would avoid the small reads but moves more bytes on every golden WIDTH cell, so it was not built.
  - The weight column multicast of R8 is not built. Weights are still per-core DRAM reads; that is the R5 weight-multicast lever.
- **Tests added**: `test_conv2d_nhwc_sharded.py`:
  - 28 cases (7 geometries × bf16 / fp32 × BLOCK / WIDTH):
    - halo-crossing 3×3, 1×1, C_in slices not a multiple of 32, grouped, depthwise, strided + dilated, wide C_in.
  - conv-028-form fp32 output.
  - conv-042 / 046 / 021 geometries with bf16 weights.
  - An env-gated (`CONV2D_NHWC_PERF_PROBE=1`) placement perf probe.

## Refinement 2 — TILE layout, block-float dtypes and fused ReLU (the Panoptic-DeepLab form)
- Date: 2026-11-26
- What was done:
  - **SUPPORTED** widened: `layout` / `output_layout` += TILE; `dtype` / `weight_dtype` / `output_dtype` += bfloat8_b, bfloat4_b; `activation` += relu. No new EXCLUSIONS were needed (conv-012's C_out = 19 is a HEIGHT cell; non-tile-aligned C_out with block-float TILE output passes on interleaved / BLOCK). `validate()` additionally rejects block-float with a ROW_MAJOR activation / output (the golden INVALID cells, which the harness skips anyway).
  - **Weight-only block float**: CB-format change only. `prepare_*` emit bf8_b / bf4_b with the same banded layout; `cb_weight_tiles` follows `weight_dtype`.
  - **TILE input = design regime R12.** Always R1 (pixels exist only after the on-device untilize). Per in-image window row and 32-column input tile-row, the reader fetches the band's `in_ct_block` tiles (interleaved: TensorAccessor; BLOCK / WIDTH TILE shards: own tiles from `cb_input_shard`, other tiles by remote L1 reads) into `cb_input_tiles`; compute untilizes them (untilize helper, in matmul_block's K-block-0 pre-hook of window-refilling units) into `cb_input_rows` in the window format (bf16 for block-float activations); the reader places the rows into the window slots (one NoC copy per tile-block when there is a single band, else per pixel at the band's `lead`), running one block ahead of compute. The untilize block count is derived on both sides from `kernels/conv2d_nhwc_common.hpp` (m-block decode + fill extent; new shared header). `conv_geometry()` takes `input_layout`: TILE input uses the window element size of the untilized format and the L1 gather alignment, and `prepare_*` follow through it.
  - **TILE output**: `LastBlockTarget::Out` + `OutputCBLayout::TileRowMajor` straight into `cb_output_rows` (tile pages, output format) + a tile writer; `reblock_and_untilize` is kept only for RM output. M blocks use a **row-pitch map** on this path (`block_m_tiles = block_h_out·ceil(block_w_out/32)`), so each matmul tile-row is exactly one output tile-row (W tile padding is per image row); the gather skips the padding rows. With 16-bit DEST the last-block hook re-points the packer at the output format (the helper only swaps interm→out format under fp32 DEST / L1 acc; bf16 partials → bf8 output would otherwise mis-pack).
  - **ReLU**: packer ReLU on the final pack only. TILE out: armed in the last-K-block post-compute hook, disarmed after the unit. RM out: armed around `reblock_and_untilize`. `LastBlockTarget::OutWithRelu` was *not* used: it arms the packer ReLU before the last K-block's pre-hook (which tilizes / untilizes and must not clamp) and never disarms it, so the next unit's spills would be clamped.
  - Kept: the `UnpackToDestFp32` partials tag and fp32-DEST partials format.
  - Reused: the R1 window / gather / K-blocked matmul / both placements' paths; Added: 2 CBs (`cb_input_tiles`, `cb_input_rows`), the tile writer branch, the shared header, the `Formats` bundle feeding the extent solve and the CB layout (single source).
- Accuracy achieved (golden runner, own tolerance table): every new unit case and golden cell passes its gate (bf8 / LoFi cells are PCC-gated at LOWER_FIDELITY_PCC; bf4_b cells pass the provisional (0.96, 0.30)).
- Golden test progress: all 11 non-HEIGHT, zero-padding cells pass (014, 015, 016, 017, 021, 027, 028, 039, 041, 042, 043). Remaining xfail_expected: HEIGHT_SHARDED cells and reflect / replicate / circular padding (Refinement 4).
- Measured device time (one fresh run each, `--profile`): 014 90.7 µs (bar 23.3), 015 149.4 µs (bar 34.7), 016 70.1 µs (bar 28.2), 017 61.9 µs (bar 13.7), 021 1120 µs (bar 170.7), 027 1269 µs (bar 870.3), 039 27.7 µs, 041 25.6 µs, 042 485 µs, 043 441 µs. The Panoptic BLOCK cells are 2.5–4.5× off their latency bars; Refinement 7 owns them. Likely levers (not measured here): for pointwise TILE input the window round trip (untilize → window → gather → tilize) can be replaced by feeding the input tiles to the matmul directly; weight multicast (R5); fewer cores per m-block on tiny shapes.
- Issues encountered: helper gaps worked around in the kernel (documented at the compute kernel head): `OutWithRelu` never disarms the packer ReLU and arms it before the pre-K-block hook; the Out target's interm→out pack-format swap is gated on fp32 DEST.
- Tests added: `tests/ttnn/unit_tests/operations/conv2d_nhwc/test_conv2d_nhwc_layouts.py` — 20 cases through the golden runner: all four layout pairs; bf16 / fp32 / bf8_b / bf4_b activations, weights and outputs; relu with RM and TILE output; 16-bit DEST with bf8 TILE output; W and C_out not multiples of 32; depthwise (multi-band) TILE input; a conv-043-like 16×16 patchify; interleaved R1 / R2, BLOCK and WIDTH TILE shards.

## Refinement 3 — Speed up the perf-flagged FLUX interleaved 3×3 profile (conv2d-001)
- Date: 2026-11-26
- What was done:
  - **Packer L1 accumulation (lamp L1) turned on.** `PACKER_L1_ACC = 1`. Root cause of the earlier wrong results / Inf: `matmul_block` arms the packer's L1 accumulation at its own packs and never disarms it. The next K-block's pre-hook tilize (and the TILE-input untilize) therefore *accumulated* onto stale CB contents. The compute kernel now disarms it (`pack_reconfig_l1_acc(0)`) at the top of the pre-K-block hook and after the matmul, before `reblock_and_untilize`. K-blocks accumulate in place in `cb_matmul_partials` in the partials format (fp32 under fp32 DEST), with no reload. conv-001: 2213 → 2083 µs.
  - **R4 weight multicast** (design regime R4, previously deferred), in the reader.
    - `load_weight_block` was factored out.
    - When every unit streams the same weight sequence (one band, one n-block) and every grid core holds a unit, one injector reads each weight K-block from DRAM. It multicasts the block into the same `cb_weight_tiles` slot on every core, using the kernel_lib mcast helper (`McastArgs` / `ttnn.Mcast`, pre-handshake).
    - Step `s` lands in slot `s mod weight_depth` on every core, so the landing address is identical everywhere.
    - Cores with fewer units than `mcast_units` run receive-only padding steps. These reserve the whole weight CB, so compute has drained every slot first, and push nothing.
    - Knobs: `WEIGHT_MCAST` (0 = per-core reads) and `WEIGHT_MCAST_ROTATE`. Rotating injectors measured flat (1584 vs 1550 µs), so the default is a fixed injector on the last core.
  - **Mcast-aware extent solve.** The per-core-read plan is solved as before. If its weight re-read bytes exceed the activation + output bytes (`_weight_dominated`), a second solve runs over the multicast-eligible plans only. That solve has the weight term removed and adds the activation traffic (window halo per fill / direct re-gather per unit), a per-unit overhead and a per-step lockstep cost (`UNIT_OVERHEAD_COST = 200`, `MCAST_STEP_COST = 50`, calibrated on conv-001 / 004 / 007 / 005).
    - Without the gate and the extra terms, the solve chose 1-row / 64-px blocks. conv-005 regressed 1.20×, conv-042 2.8× and 1024²×96→3 1.44×.
    - Without the gate, multicast at the old plans still cost 7–10% on the 1×1 / tiny-C_out cells, where the weights are a few tens of KB.
  - Reused: the reader's weight read, the weight CB and its depth, the extent solve, `split_work_to_cores`. Added: the multicast channel and its padding steps, the `Plan.weight_mcast` flag, the gate, and the mcast cost branch.
- Accuracy achieved: conv-001 PCC = 0.9999994, relative RMS = 0.00107 (before: ≈ 0.0011), shape (1, 258, 512, 256) → 256, 3×3, bf16, HiFi4, fp32 DEST. The precision-baseline unit test passes unchanged; L1 accumulation in fp32 is lossless.
- Golden test progress: the golden test_golden.py cells this run can reach (every non-HEIGHT cell) all pass: 22 passed, 3 xfail_expected (padding modes, Refinement 4). test_regression.py 16 / 16.
- Measured device time, one fresh run each, `--profile`, before (Refinement 2) → after:

  | Cell | Before (µs) | After (µs) | Ratio |
  |---|---|---|---|
  | conv-001 (perf target) | 2206 | **1563** | 0.71× |
  | conv-003 | 1244 | 1252 | flat |
  | conv-004 | 4426 | 2712 | 0.61× |
  | conv-005 | 1856 | 1825 | 0.98× |
  | conv-007 | 1162 | 766 | 0.66× |
  | conv-019 | 4893 | 3582 | 0.73× |
  | conv-020 | 3236 | 2647 | 0.82× |
  | 1024²×256→64 1×1 | 4764 | 4666 | 0.98× |
  | conv-023 | 8853 | 4909 | 0.55× |
  | conv-025 | 9729 | 7866 | 0.81× |
  | conv-027 | 1296 | 1282 | flat |
  | 1024²×96→3 | 2318 | 2078 | 0.90× |
  | conv-043 | 440 | 441 | flat |
  | conv-016 (BLOCK) | 71.5 | 36.1 | 0.50× |
  | conv-028 (BLOCK) | 934 | 680 | 0.73× |
  | conv-042 (WIDTH) | 487 | 482 | flat |
  | other BLOCK cells | — | — | within ±2% (re-measured) |

  The bar (1331.5 µs) is not reached.
- Bottleneck now:
  - Ablations at conv-001's chosen plan (2,32,8,24): stubbing weight delivery saves ≈300 µs and stubbing the matmul ≈230 µs. With every payload stubbed, the floor is ≈610 µs: activation halo DRAM traffic, the output write, and unit fill/drain that is not overlapped.
  - The weight term is now per-core NoC ingress: each core receives `mcast_units × W_band` ≈ 22 MB. It trades against the activation halo when block_m grows.
  - Next levers (scheme changes, not done):
    - per-n-group weight residency on a 2-D split;
    - a double-buffered window to overlap the next fill (lamp L2 / L5);
    - larger matmul subblocks.
- Issues encountered:
  - The helper's packer L1-acc state leak (see above). It is documented at the compute kernel head and worked around in the kernel; the helper itself is unchanged.
  - The first mcast-aware cost model regressed four cells by picking tiny blocks. Fixed with the weight-dominated gate and the activation / overhead terms.
- Tests added: `tests/ttnn/unit_tests/operations/conv2d_nhwc/test_conv2d_nhwc_weight_mcast.py`, 6 cases. Each asserts that the multicast plan was selected (descriptor semaphores) and checks the output through the golden runner. Covered:
  - bias K-block in the stream;
  - fp32 and bf16 DEST;
  - fp32 activation;
  - TILE output;
  - BLOCK-sharded input;
  - a ragged unit split (padding steps).

## Refinement 4 — HEIGHT_SHARDED placement + reflect / replicate / circular padding
- Date: 2026-11-26
- What was done:
  - **HEIGHT_SHARDED (design regime R7)** added to `SUPPORTED["memory_layout"]`. It is the one-column instance of the Refinement 1 shard gather: `_shard_map` gained a HEIGHT branch (one channel slice holding every channel, pixel-row shards over the grid cores in row-major order). Everything else is reused unchanged: the own shard is read in place from `cb_input_shard` (`ttnn.cb_descriptor_from_sharded_tensor`, zero-copy, never a `TensorAccessor` re-read of the own shard), halo pixels in neighbour shards come through the remote-read path, and RM and TILE (R12) shards, every dtype, relu, bias, the R4 weight multicast and the extent solve all work as they do for BLOCK / WIDTH.
  - **Padding modes** `reflect` / `replicate` / `circular` added to `SUPPORTED["padding_mode"]`. This is a knob-turn on the out-of-bounds coordinate map, done inside the gather, once per path:
    - `map_coord()` in `kernels/conv2d_nhwc_common.hpp` (CT `pad_mode`, torch semantics: reflect `−x` / `2(D−1)−x`, replicate clamp, circular `±D`), shared by the reader and compute.
    - R1 window fill: an out-of-image window row reads its mapped image row; out-of-image columns read their mapped pixel. Interleaved RM: one DRAM read of the band channels per mapped pixel (DRAM-congruent through `lead`). HEIGHT / BLOCK / WIDTH: per channel slice, own shard in place or a remote L1 read (a mapped pixel can live in a non-neighbour shard: circular wrap, reflect at an image edge).
    - TILE input (R12): the fetched tile range per window row is widened to cover the mapped columns; `fill_tiles()` derives the same count on both reader and compute. `place_rows` also places the out-of-image slots whose mapped pixel lies in the current tile column.
    - R2 direct gather: maps `(ih, iw)` instead of the zero copy.
    - Zeros mode compiles to exactly the previous code (`if constexpr`).
  - `validate`-side domain checks in the entry point: reflect pads `< H/W`, circular pads `<= H/W` (torch's domain).
  - Reused: the R1/R2/R12 gathers, the shard-gather remote-read path, `cb_input_shard`, all CBs. Added: the HEIGHT shard-map branch, `map_coord` + the padding-aware `fill_tiles`, the `read_pixel` mapped-pixel read in the fill, and the `pad_mode` CT arg. No new CB or kernel file.
- Accuracy achieved: every golden HEIGHT cell and padding cell passes its tolerance gate (`helpers.TOLERANCES`; LoFi / HiFi2 cells PCC-gated). The unit padding / HEIGHT cases (bf16 + fp32 DEST, HiFi4) pass PCC ≥ 0.995 and rel-RMS ≤ 0.05 on (1,12,40,32) asymmetric pads, (2,10,14,24) stride 2, (1,9,11,16) dilation 2, on every path.
- Golden test progress: HEIGHT cells 22/22 (002, 006, 008–013, 018, 024, 026, 030–038, 040, 044); padding cells 045 (BLOCK + reflect), 046 (WIDTH + replicate), 047 (interleaved TILE + circular) pass; BLOCK / WIDTH / conv-027 / conv-043 regression slice 13/13. xfail_expected is now 0 (SUPPORTED == TARGET on every axis). The 11 interleaved RM zero-padding cells were not re-run here: their path differs only by `if constexpr`-elided code and the unit suite (218 passed) covers it.
- Measured device time (one fresh run each, `--profile`), HEIGHT vs the same shape DRAM-interleaved:

  | Cell | HEIGHT (µs) | interleaved (µs) | bar (µs) |
  |---|---|---|---|
  | conv-002 | 750 | 758 | 665.8 |
  | conv-006 | 424 | 438 | 332.9 |
  | conv-008 (bf8 TILE, LoFi, relu) | 209 | 238 | 83.2 |
  | conv-009 (bf8 TILE, LoFi, relu) | 198 | 247 | 41.6 |
  | conv-010 | 35.6 | — | 54.7 (met) |

  Other HEIGHT cells: 011 9.0, 012 46.3, 013 87.7, 018 90.3, 024 378, 026 1011, 030 292, 031 7.5, 032 83.6, 033 15.4, 034 47.7, 035 115, 036 94.4, 037 40.3, 038 3.2, 040 39.4, 044 13.5.
- Findings (perf, not done here):
  - Ablation: stubbing every sharded-fill NoC read saves 40 µs on conv-002 (5%) and 44 µs on conv-006 (10%). So on the RM HEIGHT cells the shard gather is a minor term; matmul + weight delivery bind (Refinement 5's lever). The flat unit split is not shard-aligned (the solve picks ~5×32-pixel column-strip m-blocks for the lowest halo), so most window reads are remote L1. A shard-aligned split (full-width row bands) would make them local but roughly double the halo. It is bounded by that 5–10%, so it was not built.
  - On conv-008 the same stub saves 51 µs, but it saves the same on the interleaved TILE path (238 → 157). That cost is the per-tile-block fetch + barrier + untilize round trip of R12, not shard locality. It is Refinement 7's lever: feed resident shard tiles to the untilize directly / pointwise without the window.
- Issues encountered: the tracy (`--profile`) wrapper drops `-k` expressions that contain spaces (collects 0 items and silently reuses no CSV); use space-free filters.
- Tests added: `tests/ttnn/unit_tests/operations/conv2d_nhwc/test_conv2d_nhwc_padding_height.py`:
  - 72 padding cases: 3 modes × 3 geometries × 8 paths. The paths are interleaved window, forced R2 direct, interleaved TILE, HEIGHT RM / TILE, BLOCK RM / TILE and WIDTH RM. Many small HEIGHT shards mean the circular / reflect reads cross non-neighbour shards.
  - 4 HEIGHT zero-padding cases: fp32 halo, bf8 TILE relu, grouped, and pointwise RM→TILE.
  - An env-gated HEIGHT vs interleaved perf probe (`CONV2D_NHWC_PERF_PROBE=1`).
  - Negative control: mapping reflect to replicate fails all 24 reflect cases numerically.

## Refinement 5 — Speed up the perf-flagged FLUX HEIGHT_SHARDED profile (conv2d-002): weight read-once + multicast
- Date: 2026-11-26
- Starting point: the read-once + multicast variant (design regime R4) already existed from Refinement 3, and conv-002 / conv-006 already ran on it (plan bm=5, bn=all of N, bk=one tap, weight depth 2, one fixed injector on the last core). This refinement measured what binds that topology and reworked its delivery and its plan.
- Measured bottleneck at the start (conv-002, 759 µs; ablations, one fresh run each):
  - Ideal HiFi4 matmul at this split is ≈ 546 µs (max 10 M-tiles per core × 16 × 72).
  - Stubbing weight delivery saved 55 µs, the tilize 29 µs, and the writer 73 µs.
  - The writer saving is the unoverlapped tail: lockstep makes every core finish its last unit together, so that unit's output (17.6 MB at bm=5) drains with nothing to overlap it.
  - Smaller m-blocks shrink the tail but are weight-delivery-bound. With the matmul stubbed, one injector delivers a 256 / 128 / 64 KB step in 11.6 / 7.4 / 4.8 µs (≈ 3.2 µs + 30 GB/s).
- What was done:
  - **Weight depth is a solved knob for multicast plans.** `Plan.weight_depth` is searched over `WEIGHT_MCAST_DEPTHS = (2, 3)` inside the L1 budget (`_cb_layout` / `_l1_total` take the depth; the CT arg `weight_depth` and the CB size derive from it). A third slot gives the step s+1 delivery two compute steps to land instead of one.
  - **Lockstep cost model (mcast solve only).** Each weight step costs max(step compute, step delivery = `MCAST_STEP_LATENCY` + bytes / `MCAST_BYTES_PER_UNIT`), plus `MCAST_SHALLOW_STALL` per step at depth 2, plus the last unit's output drain (`OUT_TAIL_BYTES_PER_UNIT`). Constants are calibrated on the stub fit and the writer ablation above. The per-core-read solve is unchanged and so are its plans: a dead TILE-input `tz` adjustment that was computed after its only use is removed, with no behavior change.
  - **Injector placement**: each group's first (top-left) core instead of the last core. NoC0 multicast runs +x/+y, so from the rectangle's origin it fans straight into the grid. From the bottom-right corner it wraps the torus. conv-002 at the new plan: 711 → 685 µs; conv-010 at its unchanged plan: 35.5 → 34.5 µs.
  - **Parked live knobs** (correct, unit-tested at their non-default value, defaults are byte-identical):
    - `WEIGHT_MCAST_PREFETCH = 0` (reader CT `weight_prefetch`): the injector issues step s+1's DRAM read before multicasting step s, opportunistically when the slot is already free. Measured flat on conv-002 (692 vs 693 µs) and +3–4% on conv-001 / 006. A blocking version (reserve two slots) regressed conv-028 by 36% because the send waited on the injector's own compute. So the DRAM read is not the serial term of a step.
    - `WEIGHT_MCAST_GROUPS = 1`: the grid splits into row-band receiver groups, each with its own first-core injector. conv-002 measured 685 µs with 2 groups and 950 µs with 5 groups. One injector pushes the whole block per step either way, so the step does not get shorter.
  - Reused: the R4 multicast channel, `load_weight_block`, the padding steps, the extent solve and `_cb_layout`. Added: the depth dimension of the solve, the lockstep / tail cost terms, the group / sender selection, the prefetch path (parked) and the perf-probe test.
- Measured device time (µs, one fresh `--profile` run each, before → after). These are all the cells whose plan or injector changed; non-mcast cells keep identical plans and code:

  | Cell | Before | After | Plan change |
  |---|---|---|---|
  | **conv-002** (target, bar 665.8) | 751.9 | **684.5** (0.91×) | bm 5→2, depth 3 |
  | **conv-006** (bar 332.9) | 409.1 | **389.1** (0.95×) | bm 5→2, bk 8→16, depth 3 |
  | conv-001 | 1555.7 | 1494.0 | bk 24→16, depth 3 |
  | conv-004 | 2712.4 | 2538.0 | depth 3 |
  | conv-007 | 766.7 | 699.4 | bm 5→3, depth 3 |
  | conv-008 | 207.1 | 206.6 | depth 3 |
  | conv-010 | 35.5 (3-run median) | 34.0 | injector only |
  | conv-018 | 95.9 | 88.8 | bk 10→5 |
  | conv-019 | 3584.6 | 3547.1 | bm 3→2, depth 3 |
  | conv-023 | 4894.8 | 4108.2 | bm 1→2, bk 3→2, depth 3 |
  | conv-025 | 7859.7 | 7350.3 | depth 3 |
  | conv-026 | 1022.8 | 1005.0 | bm 10→4, bk 13→25, depth 3 |
  | conv-028 (BLOCK) | 678.9 | 586.9 | bm 1→2, bk 12→6, depth 3 |
  | conv-034 | 47.8 | 47.0 | depth 3 |
  | conv-036 | 93.0 | 89.7 | bm 4→3, depth 3 |
  | conv-045 | 69.6 | 66.9 | bk 20→12 |
  | conv-047 | 61.6 | 53.6 | bk 27→9 |

  A first calibration (latency 320) moved conv-010 to bm=2. That measured +4.5% (3-run medians 35.5 → 37.1), because 4 vs 3 M-tiles per core outweigh one fewer step. Halving the latency term returned it to its old plan.
- Accuracy achieved: conv-002 and conv-006 PCC ≈ 1.0 (rounds to 1.0000000), relative RMS 0.00107 (bf16, HiFi4, fp32 DEST). All 17 changed cells plus conv-003 / 005 / 042 pass `helpers.TOLERANCES` through the golden runner.
- Golden test progress: changed-cell slice 20 / 20 through the golden runner. test_golden.py for conv-001 / 002 / 006: 3 / 3. Unit directory: 228 passed, 58 skipped (env-gated perf probes).
- Findings / remaining headroom (not done here):
  - conv-002 at 684.5 µs is 2.8% over the 665.8 µs bar. At bm=2 / depth 3 weight delivery (524 µs with the matmul stubbed) and the matmul (≈ 546 µs ideal) are **balanced**, so both have to shrink.
  - Where to shorten delivery:
    - A step is bound by one injector pushing the whole K-block, not by DRAM (prefetch flat) or by aggregate links (groups flat).
    - Next lever: two concurrent injectors, each multicasting half of the block to the whole grid. This needs a split ack/wait receive: the helper's `receive()` acks and waits in one call, so two cross-sending channels deadlock.
    - A dedicated non-computing injector measured 701 µs (worse) on conv-002, but 1438 vs 1494 µs on conv-001. It could be path-gated in a later round.
  - conv-006 (389 vs 332.9 µs) has the same structure at half the N; its tilize and tail are a larger share.
- Issues encountered: under `--profile` a host-side exception still reports PASS and leaves no CSV row for the op. Every number above comes from a session whose profiled op count matched the requested case ids; one early number from a broken experiment was discarded.
- Tests added:
  - `test_conv2d_nhwc_weight_mcast.py::test_conv2d_nhwc_weight_mcast_knobs`, 10 cases: depth 2 / 3, prefetch at depth 2 and 3 (bias K-block, ragged padding steps), and 2 groups, each on the wide and the ragged geometry. Each asserts the multicast plan and the solved depth.
  - `test_conv2d_nhwc_perf_guard.py`: an env-gated (`CONV2D_NHWC_PERF_PROBE=1`) device-perf probe over any golden case by id.

## Refinement 6 — Speed up the perf-flagged DRAM-bound pointwise profile (conv2d-005)
- Date: 2026-11-26
- What was done:
  - **Bank-run pointwise gather** (`BANK_RUN_GATHER`, CT `bank_run`). Applies to R2 direct, 1×1 / stride-1 / unpadded, RM DRAM-interleaved input with one panel row per whole input page.
    - An m-block's pixels are consecutive pages `P0 …`. Its matmul rows are ordered bank-major: group g = local pixels `g, g+B, g+2B, …` (B = DRAM banks), and `conv2d_nhwc_common.hpp::bank_group` is the single map.
    - Each group is contiguous in one DRAM bank. The reader fetches it with runs issued in `BANK_RUN_PIECE_BYTES` (8 KB) pieces, round-robin over the banks, with a per-unit bank-start stagger. This replaces one 512 B read per pixel.
    - Rows are independent in the matmul, so compute is unchanged.
  - **Writer twin.**
    - The writer follows the same map. When a row is one output page (one full-width n-block, `bank_run_coalesced`), it writes each group segment with ONE write; otherwise it writes per pixel at the permuted page.
    - The writer waits / flushes / pops per batch of `OUTPUT_WRITE_BATCH` = 4 tile-rows (a divisor of block_m). `cb_output_rows` is sized 2 batches on pointwise geometries.
  - **Resident weights** (`WEIGHT_RESIDENT`, CT `weight_resident`). When every unit streams the same K-block sequence (one band, one n-block, no multicast) and `weight_depth % num_k_blocks == 0`, each weight slot keeps its K-block. The reader reads each block once per core and only re-pushes after that. This is general: it also applies to unchanged plans of other shapes, where it only removes DRAM reads.
  - **Extent solve (pointwise only).**
    - Whole-pixel K-blocks (`block_k = tap_tiles`, what the bank run needs) are tried first.
    - Resident weights are priced as read once per core, plus `UNIT_OVERHEAD_COST` per unit.
    - `_weight_dominated` returns False when the weights are resident.
    - Plan diff over all 47 golden cells: only conv-005 (bm 16 → 11), conv-022 (bm 32 / bk 4 → bm 16 / bk 8) and conv-027 changed.
  - Reused: the R2 gather loop, the K-block CB handshake, `_cb_layout` / `_l1_total`, the R1 bank-run idea. Added: the bank-group map, the gate functions `_pointwise_direct` / `_bank_run_applies` / `_bank_run_coalesced_write` / `_weight_resident`, the writer batch and the solve tweaks.
- Measured device time (µs, `--profile`):

  | Cell | Before | After |
  |---|---|---|
  | **conv-005** (bar 1123.7) | 1845.6 | **1084** (median of 1088 / 1084 / 1076) |
  | conv-022 (bar 3277) | 4676.8 | 1640 |
  | conv-027 | 1271.4 | 516.8 |

  - Lever steps on conv-005:
    - Bank-run gather + writes: 1846 → 1235.
    - Read pieces: reader-only 941 → 866, flat in the full op.
    - Writer batch 4: 1098 → 1067 at the time (batch 8: 1073).
    - Resident weights: 1235 → 1067.
    - Solve picks bm=11 (better balance across cores, 154 vs 160 tile-rows on the busiest core): 1038 in a single run, 1084 median later.
  - Ablations on conv-005 before any change: reader-only 1312, writer-only 645, compute-only 411, all stubbed 207. The reader was the binding stage.
- Accuracy achieved: all changed cells and the guard set pass `helpers.TOLERANCES` through the golden runner (bf16 HiFi4 fp32-acc; fp32 unit cases too).
- Golden test progress: slice of 15 / 15 through the golden runner (perf-guard probe): 005, 022, 027, 001, 043, 047, 002, 028, 042, 008, 011, 014, 019, 044, 031. Unit directory: 236 passed, 58 skipped.
- Issues encountered:
  - The first resident-weight pricing was not scoped to pointwise shapes. It re-planned 13 3×3 cells (fewer K-blocks, multicast off) without any measurement, so the solve-side change was scoped to `_pointwise_direct`.
  - Small pointwise shapes split N for occupancy, so the reader bank run was made independent of the n-split, and the writer falls back to per-pixel permuted writes.
  - The NoC-estimator CLI is not built on this box (`--build-tests`), so no NPE bracket.
- Findings / remaining headroom:
  - conv-005 is DRAM-throughput-bound at about 360 GB/s combined (peak 512). Reader-only reached about 300 GB/s even with 32 KB bank runs, so per-read size is no longer the limit. The likely limit is NoC0 link congestion near the DRAM columns.
  - Next lever: split reads across both NoCs. This needs a second producer handshake or `DM_DYNAMIC_NOC`, not done here.
- Tests added: `test_conv2d_nhwc_pointwise.py`, 8 cases: ragged bank groups + bias (two weight slots), multi-image-row blocks, multi-row coalesced writes, ragged w-block; bf16 and fp32. Each asserts the bank-run path was selected.

## Refinement 7 — Speed up the perf-flagged Panoptic-DeepLab profile (conv2d-008, conv2d-009; then the latency-bound 010–017)
- Date: 2026-11-26
- What was done (first located by ablation on conv-008 / 009, with temporary stub switches since removed; baseline 209 / 199 µs):
  - **One-time zeroing** (reader). `zero_l1` issued one 512 B read per 512 B, about 15–20 µs at kernel start on 008 / 009 (all-stubbed floor 25 / 29 µs → 5 / 14 µs without it). Now:
    - it zeroes the first 512 B from MEM_ZEROS, then doubles the zeroed prefix with local copies;
    - `cb_im2col_rows` is zeroed only where a byte can be read before it is written: the direct gather, or TILE output with `W_out % 32 ≠ 0` (host CT `zero_im2col_ring`);
    - the window is zeroed only when the band channels do not fill a slot (`window_slots_full`).
  - **Batched TILE-input fill.** The reader hands compute `fill_batch = 16 / in_ct_block` blocks per barrier instead of making a reader ↔ compute round trip per block. Block indices are tracked locally, so a batch may wrap the CB while pushes and pops stay per block. `cb_input_tiles` holds up to a whole fill (≤ 256 KB), so every read of the next fill is issued while compute still runs the previous unit. Knobs: `FILL_BATCH_TILES`, `FILL_RING_BATCHES`, `FILL_TILES_RING_MAX_BYTES`.
  - **Untilize lookahead** (compute). The next unit's fill is untilized in the pre-hook of this unit's last K-block, so the reader's placement and the next first gather overlap this unit's last matmul. The reader's order is unchanged.
  - **Partial-grid weight multicast** (`WEIGHT_MCAST_PARTIAL_GRID`). When there are fewer units than cores (the BLOCK cells, 64 units), the receiver set is the cores holding a unit. Before this, every core re-read the whole weight from DRAM (conv-015: 40 MB). Gated on ≥ 2 receivers and a per-core stream ≤ 8 MB (`MCAST_PARTIAL_MAX_STREAM_BYTES`): conv-021's 24.8 MB stream to 16 cores measured 1304 µs vs 1112 µs.
  - **Resident-weight upgrade** (`_with_resident_weights`). When a chosen non-multicast plan streams one K-block sequence and `weight_depth = num_k_blocks` fits, the weights are read once per core (conv-009: 26 MB → 8.6 MB). `_weight_dominated` prices resident plans per core, and a resident weight ≤ 64 KB never takes the multicast (`MCAST_MIN_RESIDENT_WEIGHT_BYTES`; conv-012 measured 20.3 µs per-core vs 26.1 µs multicast).
  - **Tile-direct regime "tiles"** (`TILE_DIRECT`, `_tile_direct_applies`). Applies to 1×1 / stride 1 / no padding on TILE input + TILE output, W and C_in 32-aligned, one band, no bias. The input tiles are the A tiles, so the reader copies them (coalesced per shard run) straight into `cb_im2col_tiles`. There is no window, fill, untilize, gather or tilize. `_act_bytes` counts no DRAM for an L1-sharded input.
  - **Stateful packet gather.** The strided / chunked window gather issues its per-pixel copies with `noc_async_read_one_packet_set_state` / `_with_state`. Size and source are set once per panel, and the copy address advances incrementally (conv-013: 48.8 → 42.5 µs).
  - Reused: the R1 window fill, the R4 multicast channel, the resident-weight reader path (R6), `_cb_layout` / `_l1_total`, and the matmul / tilize / untilize helpers. Added: the fill rings and queue, the lookahead hook, the tiles regime (reader branch + layout), the zeroing gates, the multicast / resident gates, and the env-gated plan log (`TT_CONV2D_NHWC_LOG_PLAN`).
- Measured device time (µs; one fresh `--profile` run each, all 47 golden cells; R6 baseline → now):

  | Cell | Before | After | Bar |
  |---|---|---|---|
  | **conv-008** | 205.3 | **174.0** | 83.2 |
  | **conv-009** | 198.7 | **134.1** | 41.6 |
  | conv-010 | 34.2 | 31.9 | 54.7 ✓ |
  | conv-011 | 9.0 | 8.4 | 21.3 ✓ |
  | conv-012 | 47.9 | 20.0 | 189.5 ✓ |
  | conv-013 | 86.4 | 42.7 | 26.9 |
  | conv-014 | 91.0 | 24.0 | 23.3 |
  | conv-015 | 147.7 | 45.2 | 34.7 |
  | conv-016 | 34.6 | 21.9 | 28.2 ✓ |
  | conv-017 | 62.0 | 23.0 | 13.7 |

  Other cells moved too:
  - Faster: 003 1246 → 901, 026 1012 → 755, 043 441 → 270, 046 62 → 34, 035 115 → 82, 029 2115 → 1866, 028 588 → 515, 024 380 → 341, 030 282 → 237, 032 85 → 64, 036 93 → 74, 040 40 → 31, 033 14.6 → 7.7.
  - No cell is slower by more than the ~2% noise band. 021 / 031 / 038 regressed under an ungated partial-grid multicast, so the gate above was added, and they are back to 1071 / 7.0 / 3.3.
- Accuracy achieved: PCC 0.99976–0.99983, relative RMS 0.020–0.024 on conv-008, 009 and 012–017 (bf8 / LoFi / fp32 acc). Numerics are unchanged by construction: tile-direct feeds the same bf8 values the untilize → tilize path produced.
- Golden test progress:
  - The perf-probe runner (same `run_conv2d_nhwc`, same tolerances) passes all 47 golden cells.
  - `test_golden.py -k TILE` passes 39 / 39.
  - Unit directory: 236 passed, 58 skipped (env-gated perf probes), plus the 5 new cases.
- Issues encountered:
  - The first ablation hook for the fill hung (the compute stub still untilized), which was fixed in the hook.
  - Tile-direct first chose 512 tiny n-split units without multicast on conv-016 (34 → 96 µs), because its activation was priced as DRAM traffic. Fixed with sharded act = 0 in `_act_bytes`.
  - Full-sync DEST (to get 2×4 subblocks under fp32 acc) measured worse everywhere (it loses fast tilize and pack / math overlap); not kept.
- Findings / remaining headroom:
  - **conv-008** (174 µs): compute-only (tilize + matmul + L1-acc packs) measures 114 µs, reader-only 84 µs, and the multicast weights add ≈ 20 µs. The weight stream is delivered once per unit (2 units / core); keeping the whole 627 KB weight resident under the multicast would halve it, but needs the lockstep to skip re-delivery.
  - **conv-009** (134 µs) is output-DRAM-heavy (17.8 MB bf8 output to DRAM interleaved) and tilize-heavy: 702 A tiles per core vs only 4 N-tiles of reuse.
  - The fill is still serialized behind compute, because the untilize needs the compute engine. HEIGHT-shard locality is not used: 32-column strip m-blocks pull most window tiles from remote shards and fetch 3 tile-columns for 34 columns.
  - Next levers, not done because each is a scheme change:
    - shard-aligned flat m-blocks with a per-core window (one fill per core, mostly local reads);
    - a rolling window across vertically consecutive units;
    - L1-sharded output.
- Tests added: `test_conv2d_nhwc_tile_direct.py`, 5 cases. They cover interleaved bf16 (ragged H and C_out), interleaved bf8 + relu, HEIGHT, BLOCK (one K-block row split over several shard runs) and WIDTH. Each asserts that regime "tiles" was selected.

## Perf 1
- Date: 2026-11-27. Perf tournament, round 1 (three waves). `SUPPORTED` is unchanged.
- **Focus:** conv2d-009 (PERF FOCUS priority 1): (1,256,512,64), C_out 128, 3×3, s1, p1; bf8 act / weight / out; TILE in and out; HEIGHT_SHARDED input with DRAM output; fp32 DEST, LoFi, ReLU. Bar 41.6 µs.
- **Result on the focus:** 134.1 → **108.0–109.2 µs**, about 1.23× (3 runs, final commit). The bar is still not met.
- **Measurement:** device kernel ns via `--profile`, one fresh run per point. Contested cells were re-measured as alternating HEAD / candidate pairs on the same chip. Stage zones come from `MaybeDeviceZoneScope` (see Instrumentation).

### Instrumentation (permanent)
- **Header:** `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (new in this tree): `MaybeDeviceZoneScope` = `DeviceZoneScopedN`.
- **Always-on zones**, per unit or per fill:
  - reader: `reader_unit`, `reader_fill`, `reader_uiw_token`, `reader_w_bcast`;
  - compute: `compute_unit`, `compute_window_wait`, `compute_untilize_fill`;
  - writer: `writer_unit`, `writer_first_wait`, `writer_fill_reads`, `writer_final_barrier`.
- **Per-K-block zones are opt-in** through `ConvKBlockZone` in `conv2d_nhwc_common.hpp`. Set `TT_CONV2D_NHWC_KB_ZONES=1` and the host defines `CONV2D_NHWC_KB_ZONES`. Covered zones: `reader_w_reserve`, `reader_a_reserve`, `reader_gather_issue`, `reader_kb_barrier`, `reader_w_mcast`, `compute_tilize`.
  - Why opt-in: these zones run up to hundreds of times per core, and under the profiler they cost real time. Always on, they measured conv2d-031 6.93 → 7.64 µs and 012 20.3 → 24.7 µs; with them compiled out, both returned to baseline.

### Measured breakdown (conv2d-009, HEAD fead77c, 134.1 µs)
- **Plan:** window regime, bm=13 (13 output rows × 32 cols), bn=4, bk=6, 3 K-blocks, resident weights, 110 cores × 3 units.
- **Zones, p50:**
  - compute threads are the critical path at ~125 µs; the writer sat in `writer_first_wait` for 94 µs;
  - `compute_tilize` 29 µs, including its wait on the gather;
  - `compute_untilize_fill` 35 µs, including its wait on the reader's fill reads;
  - `reader_fill` 46, `reader_gather_issue` 23, `reader_w_reserve` 18 µs.
- **Cumulative peel** (payload stubbed, synchronization kept), µs: full 134.7 → −write 133.0 → −gather 127.3 → −fill reads 114.2 → −untilize 104.6 → −tilize 83.9 → −matmul 64.0.
  - Solo removals were all smaller: −matmul 118.9, −tilize 117.6, −gather+fill 122.5.
- **What the 64 µs floor holds:**
  - the fp32 partial packs: 3 K-blocks × 52 tiles per unit, ≈30 µs of matmul-loop time with the LLK matmul skipped;
  - a ≈22 µs reader ↔ compute fill ping-pong stall.
- **Ranked by measured headroom:**
  1. compute: partial spills and the fill chain;
  2. tilize, 20.7 µs;
  3. matmul, 19.8 µs;
  4. fill reads, 13 µs;
  5. untilize, 9.6 µs;
  6. gather, 5.7 µs;
  7. writer, 1.7 µs.
- **Ceiling:** no DM ceiling was needed. Compute was the critical path, and the output write (17.8 MB to DRAM) peeled for only 1.7 µs.

### Portfolio and verdicts (009 numbers are HEAD-of-that-wave → candidate, same chip)

**Wave 1** (base fead77c)

| Idea | Verdict | 009 (µs) | Domain / notes |
|---|---|---|---|
| fill_ahead: the reader issues the next fill early | NULL / regression in every variant (134.6–140.0) | — | The fill is NoC-throughput bound and the reader is near-critical. |
| → **writer_fill**: BRISC reads the fill a unit ahead, merging same-shard runs | **WIN** | 134.9 → 130.8 | All TILE-input window cells: 008 −8.6%, 013 −10%, 043 −7.6%, 045 −8.9%; RM flat. |
| fullk_row_stream: whole K per output block on the gather path | NULL | 134.8 → 133.7 | 013 −4.5%, 032 −7–10%. The fill path absorbed the gain. |
| **tilize_from_window**: compute tilizes A panels from the window; no gather | **WIN** | 134.2 → 128.1 | Every window cell, minus one carve-out (below). 013 −36%, 043 −46%, 032 −12.6%, 047 −12%, 008 −7.3%. |

**Wave 2** (base 16769b4)

| Idea | Verdict | 009 (µs) | Domain / notes |
|---|---|---|---|
| **fullk_on_tfw**: one whole-K block per unit; bf8 A; fill placed before the weight | **WIN** | 127.9 → 115.2 | 013 −9%, 047 −5%. Gates below. L1-inexpressible at the solved extents: 008, 015, 043. |
| untilize_into_window v1 | NULL on 009 (127.3 → 126.6) | — | 043 −24%. Re-done in wave 3. |
| **tail_balance**: cb_output_rows holds a whole unit | **WIN** at the time | 126.9 → 119.0 | Under whole-K, 009 is flat (114–117 either way) and 008 is −2–3%. Kept as the one path: it is correct and host-only, and flat is not a carve-out. |

**Wave 3** (base 5eaad7c)

| Idea | Verdict | 009 (µs) | Domain / notes |
|---|---|---|---|
| **weight_bcast_startup**: a resident weight is multicast once in a prologue | **WIN** | 114.5 → 109.5 | 012 −23%, 032 −22%, 003 / 027 −10%, 005 −5%. The per-step variant measured 133.8 µs and is deleted. |
| fill_overread: edge split | MIXED, not graduated | 117.3 → 110.1 | Measured regressions on 013 (+8.6%) and 015 (+3.8%). It rewrites the same fill path untilize_into_window replaces. |
| fill_overread: wider units | NULL | 110–111 | At a fixed bm the unit width does not matter. bm=20 (2 units/core) measured 102.6 µs, a lead for the extent solve. |
| **untilize_into_window v2** (ported on whole-K) | **WIN** | 115.4 → 108.9 | 043 −24%; 008 / 013 / 015 flat. Reflect and replicate added; bit-identical everywhere. |

**Precision:** every graduated path is bit-identical to its baseline under the same compute config, or (whole-K with bf8 A) has identical PCC and rel-RMS: 009 PCC 0.99976, rel-RMS 0.0242.

**Precision-trading option, recorded and not graduated:** whole-K on 16-bit DEST. conv2d-026 rel-RMS went 0.0143 → 0.0225 (within contract, 0.13) at flat device time.

### What graduated (commits 16769b4, 5eaad7c, 5387943)

Each pattern is the single path for its domain.

- **tilize_from_window.**
  - **Domain:** every window-regime cell whose M-tiles each lie in one output row.
  - **Deleted on that path:** the reader's im2col gather and cb_im2col_rows.
  - **Window:** whole-window CB pages, 2 deep when that fits the budget.
  - **Carve-out (inexpressible):** RM output where a 32-row M-tile spans two output rows (021, 031, 036–039, 042). Those panel rows are not at one uniform stride, so they keep the gather.
- **writer_fill.** The writer is the sole producer of cb_input_tiles for every TILE-input window cell. The reader's fill tile reads are deleted. No carve-out.
- **fullk_on_tfw.** On tfw cells, every unit is one K-block when that footprint fits, and the A block is bf8 for one-band bf8 TILE input. Carve-outs:
  - **16-bit DEST** (precision): measured 1.6× rel-RMS.
  - **Plans where whole K would cost the second tfw window** (measured regression): 029 went 1542 → 1884 µs.
  - **Reader order:** fill-before-weight only when there is a single weight slot. Weight-first with one slot deadlocks, and fill-first elsewhere was mixed (030 +7%, 015 +5%).
- **Whole-unit cb_output_rows.** Applies wherever it fits the budget; no carve-out.
- **untilize_into_window.**
  - **Domain:** TILE-input tfw cells with one channel band and zeros, reflect or replicate padding.
  - **Deleted on that path:** the reader's placement copies and the cb_input_rows ping-pong; cb_input_rows becomes a one-page token.
  - **Carve-outs (inexpressible):** circular padding (the mapped tile would be packed outside the window row) and multi-band input (an untilized row is not one slot).
  - **Shared budget:** `_tfw_window_cbs` is used by both the descriptor and `_fullk_plan`.
- **weight_bcast_startup.** Applies to every resident-weight plan on ≥ 2 cores.
  - **Carve-out (measured regression):** single-tile weights. conv2d-011 went 8.2 → 9.1 µs (+11%).

### Whole op and guard set

All 47 golden cells, one profiled run each on chip 0: fead77c baseline vs the final commit's code (µs).

**Focus and high-perf cells**

| Cell | Before | After | Change |
|---|---|---|---|
| 009 | 133.0 | 110.0 (108.0–109.2 on re-runs) | |
| 008 | 175.7 | 154.8 | −12% |
| 013 | 42.5 | 21.4 | now under its 26.9 bar |
| 015 | 45.2 | 41.4 | |
| 017 | 23.0 | 23.2 | flat; tiles regime, untouched |
| 005 | 1065 | 995 | |

**Largest other gains**

| Cell | Before | After |
|---|---|---|
| 026 | 755 | 238 |
| 043 | 269 | 95 |
| 030 | 244 | 126 |
| 032 | 64.4 | 43.1 |
| 024 | 353 | 275 |
| 029 | 1858 | 1464 |
| 041 | 26.1 | 18.7 |
| 034 | 42.8 | 34.1 |
| 044 | 12.3 | 9.7 |
| 027 | 517 | 458 |
| 003 | 900 | 802 |

**No-regression result.** Every cell flagged above +3% was re-measured as alternating HEAD / candidate pairs:
- 012 and 031: profiler zone cost, fixed by making the per-K-block zones opt-in.
- 016, 030, 040: noise. 040 over 4 pairs: 30.9 vs 30.1 µs median.
- 036 (untouched path): +1.1% median over 7 pairs.
- 038 is below the 32-tile measurement floor.

**Golden and unit tests:** golden 63/63 after every graduation and on the final commit. Unit directory: 241 passed, 58 skipped.

### Remaining headroom on 009 (108 µs vs the 41.6 µs bar)
- **Startup tail:** compute p50 85 µs vs max 107 µs. The slow cores wait in `compute_untilize_fill` (p50 25 / max 46 µs) on the writer's first fill reads (`writer_fill_reads` max 56 µs), which run under startup NoC contention.
- **Leads:**
  - fewer, larger units: bm=20 measured 102.6 µs, and the extent solve does not consider it yet;
  - splitting the first fill's reads between writer and reader;
  - a rolling window across vertically adjacent units.
- **Per unit:** tilize from the window is ≈7.5 µs per unit, and matmul plus output pack are ≈13 µs per unit.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::tilize | capability | The helper can only tilize from the front of its input CB: it waits and pops per block, and the unpack address is the CB read pointer. It has no way to tilize from an arbitrary L1 offset inside a resident CB page that must not be popped per panel, at a row stride (s_w × tap_tiles) different from the block width. Wanted: a tilize variant taking a source address and a row stride. | 134200 (gather + helper tilize, conv2d-009) | 128100 | kernels/conv2d_nhwc_compute.cpp:105 (`tilize_from_window_block`; unpack-pointer move at :147) |
| compute_kernel_lib::untilize | capability | The helper always packs at its own output CB's write pointer and reserves / pushes per block. It cannot pack a block to a destination address inside another CB's page (the window slot of an untilized tile-row). Wanted: an untilize variant taking a destination address and row pitch, with no CB push. | 115400 (helper untilize + reader placement, conv2d-009); 124700 on conv2d-043 | 108900; 94800 on conv2d-043 | kernels/conv2d_nhwc_compute.cpp:182 (`untilize_into_window`; pack-pointer move at :208) |

### Summary
All 9 ideas were measured. 6 graduated (tilize_from_window, writer_fill, fullk_on_tfw, whole-unit output CB, untilize_into_window, weight_bcast_startup). 2 were null (reader-side fill_ahead, fullk_row_stream on the gather path) and 1 mixed and not graduated (fill_overread edge split). conv2d-009 went 134.1 → 108–109 µs with no guard-set regression.

## Perf 1 (tournament 2 — conv2d-008 focus)
- Date: 2026-11-27. A second fan-out perf tournament (HEAD c278018); the "## Perf 1" entry above is the first. `SUPPORTED` is unchanged.
- **Focus:** conv2d-008 (PERF FOCUS priority 1): (1,128,256,256) → 256, 3×3, s1, p1; bf8 act / weight / out; TILE in and out; HEIGHT_SHARDED; fp32 DEST, LoFi, ReLU. Bar 83.2 µs.
- **Result on the focus:** 153.7 → **122.7–124.9 µs** (−20%), bit-identical output (PCC 0.99976, rel-RMS 0.0242 both). The bar is still not met.
- **Measurement:** device kernel ns via `--profile` and the golden-runner perf probe, one fresh run per point. Contested cells were re-measured as alternating HEAD / candidate pairs on the same chip. Tools: `perf_experiments/_r2_tools/` (`prof.sh`, `all47.sh`, `zones.py`, and `ablation.patch`, the temporary stub switches; not committed into the op).

### Measured breakdown (conv2d-008, HEAD c278018, 154.0 µs)
- **Plan:** window regime with tfw + uiw; bm=5 (5 rows × 32 px); bn=8; bk=8 (one tap); nkb=9; weights streamed by lockstep multicast (depth 3); 110 cores, 208 units (2/core); L1 1.117 / 1.302 MB.
- **Cumulative peel** (payload stubbed, synchronization kept), µs: full 154.0 → −output write 152.8 → −fill reads 125.8 → −untilize 119.0 → −weight read + multicast 119.0 → −tilize 100.9 → −matmul 54.1.
- **The 54 µs floor** is compute_unit at 53 µs with everything stubbed: 9 K-blocks × 40 fp32 packer-L1-acc partial packs per unit (360 packs, ~87 cycles each).
- **Ranked:**
  1. partial spills, ~47 µs;
  2. matmul (later measured at ~94% of LoFi FPU peak, see below);
  3. fill reads, 27 µs (3 tile-columns read for a 34-column window, ~4.2× overread, plus startup contention);
  4. tilize, 18 µs (360 panels per unit, of which only 168 are unique);
  5. untilize, 6.8 µs;
  6. write, 1.2 µs;
  7. weights, 0.
- **Ceiling:** no DM ceiling was needed. The partial spills were compute-thread work, and the matmul became the floor once they were gone.

### Portfolio and verdicts (008, HEAD → candidate, µs; chips 1–3)

| Idea | Verdict | 008 | Domain / notes |
|---|---|---|---|
| **rowstream_fullk** | **WIN** | 153.5 → 123.9 (3 runs) | Whole K in DEST per output subblock, so every output tile is packed once; resident weights via the one-shot broadcast; mode 2 tilizes the unit's unique window panels once (168 vs 360 on 008). Menu: per-M-tile dense A (helper-expressible) 136.0; dedup panel set 122.2–124.8; deferring the next fill's untilize was flat on 008 and worse on 009 (130 vs 119). The agent measured 009 +13% and 015 +6%. |
| kcol_dedup | WIN, superseded | 155.0 → 123.7 (7 runs) | Converged on the same design (whole K + panel dedup + resident weights). Intermediate menu: dedup on the 1-tap K-blocks 141.5; one kernel column per K-block without dedup 143.7; column K-blocks + dedup 136.4. It conflicts with rowstream (same stage, same mechanism) and is not graduated. Rowstream wins more elsewhere (032 −22% vs −5–7%, 047 −18% vs flat). |
| **fill_reads** (first fill split across NCRISC + BRISC) | **WIN** on per-step-multicast plans | 154.7 → 143.1 (3 runs) | 043 −7.5%, 047 −8.6% (047 now takes rowstream). Measured regression without the multicast lockstep: 009 108 → 111–119. NULL options: half-face side-tile reads 152.2 (≈18 small reads per row); fast block-address issue 153.4; batch 1 / 4 noise / 161. Regressions: trid lookahead 4 at 185–199 (congestion); wfast+rot unit order on 009. |

### What graduated
- **rowstream** (commit e99339a).
  - **Domain:** fp32-DEST, one-band tfw cells that fit the L1 budget. TILE or RM output; with or without bias, which is folded into the whole-K weight slot as an extra tile-row; any padding mode tfw takes.
  - **What it changes:** the panel-set A block, the raw-index whole-K matmul, and single output packs. The K-blocked tfw path stays for everything outside that domain.
  - **Carve-outs, both measured regressions** (`_rowstream_carved_out`, written as narrow exceptions):
    1. **No shared panels (block_h_out = 1, or no vertical tap overlap) and one unit per core.** Nothing is deduplicated, and the startup weight broadcast is exposed where the K-blocked plan streams weights under compute. 011 8.3 → 10.9, 015 41.5 → 43.8, 018 84.2 → 98.3, 044 9.7 → 11.7 µs. With ≥ 2 units it wins: 045 57.2 → 40.1, 010 30.4 → 29.1.
    2. **The K-blocked plan already has resident weights, with ≥ 3 units per core.** 009 108.3 → 115.5 / 123.0: compute p50 improved 83.7 → 77.9, but writer_fill_reads max grew 56.8 → 73.1 on the contended slow cores. 029 1461 → 1540. 003 falls in the same class and was flat (804 → 783).
  - **Not carved out:** 16-bit DEST was never in the domain (Perf 1's precision finding on whole-K, conv2d-026). L1-inexpressible cells (043, 001/002-class bf16 FLUX) fall back automatically.
  - **Instrumentation:** new zones `compute_rs_tilize`, `compute_rs_weight_wait`, `compute_rs_matmul` (per unit); the existing `compute_unit`, `compute_untilize_fill` and `compute_window_wait` are kept on the new path.
- **fill split** (commit 7e353a0).
  - **What it does:** on TILE-input window plans with the per-step weight multicast, the reader reads the second half of each core's first fill, handing each batch to the writer via a 16 B token CB. The writer stays the only producer of `cb_input_tiles`.
  - **Carve-out (measured regression):** plans without the multicast lockstep (009, above).
  - **Inexpressible:** a first fill larger than the tiles ring; the kernel falls back to the writer-only path.

### Whole op and guard set
All 47 golden cells, one profiled run each on chip 0: HEAD c278018 vs the final code. Changes beyond ±2.5% (µs), only cells over 32 tiles:

| Cell | HEAD | Final | Change |
|---|---|---|---|
| 008 (focus) | 153.7 | 122.7 | −20% |
| 020 | 2558 | 1550–1592 | −38% |
| 045 | 57.2 | 40.1 | −30% |
| 032 | 43.0 | 33.6 | −22% |
| 047 | 44.8 | 36.7 | −18% |
| 013 | 22.1 | 20.3 | −8% |
| 034 | 34.1 | 31.4 | −8% |
| 043 | 94.3 | 87.8 | −7% |
| 010 | 30.4 | 29.1 | −4% |

- **No-regression check:**
  - Flags on untouched paths were re-measured as 3 alternating pairs and are noise: 029 1477 vs 1485 (carved out); 041 19.9 vs 20.2; 036 73.2 vs 74.1; 012 tiles regime, 18–22 jitter.
  - 005, 027 and 030 moved −3% or less.
  - No other cell moved beyond ±2.5%.
- **Golden:** 63/63 after each graduation and on the final commit. Unit directory: 241 passed, 58 skipped.

### Remaining headroom on 008 (≈123 µs vs the 83.2 µs bar)
- **The matmul is at the FPU roofline:** compute_rs_matmul is 74 µs for 2 units, ≈17 cycles per LoFi tile-matmul against 16 ideal. 208 units on 110 cores leave ~6% imbalance.
- **What remains is serial with it on the compute threads:**
  - window tilize: 18 µs p50, 28 max;
  - fill untilize plus its wait on the fill reads: 25 µs p50, 36 max.
- **The startup weight broadcast** (29 µs, NCRISC) is hidden (weight wait 0.03 µs), but it shares the NoC with the first fill.
- **Leads:**
  - the centre tap column (j = 1, pad 1) of each panel row is exactly the input tile, already bf8. Copy it as an A page instead of untilize → tilize: −1/3 of the tilize;
  - a fill split adapted to the rowstream startup, with the broadcast and the first fill on different NoCs;
  - 009's fill-read contention tail is the blocker for extending rowstream there.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::matmul_block | capability | in0 is read at consecutive tile indices from the CB front (`in0_index++` per K step); there is no per-K-step in0 index or offset hook. So it cannot read an in0 view whose rows overlap: M-tile r's K tile (i, j, c) is panel (r·s_h + i·d_h, wl, j) of a shared panel set. Wanted: an in0 index functor (or row stride < block_k) on the in0 side. | 136000 (helper-expressible per-M-tile dense A, conv2d-008); 153700 (HEAD helper, 9 K-blocks) | 122700 | kernels/conv2d_nhwc_compute.cpp:470 (`rs_matmul_row`; justification at :343) |
| compute_kernel_lib::tilize | capability | Same gap as Perf 1's tilize_from_window row: it tilizes only from the front of its input CB, with a wait / pop per block. Here every unique panel is tilized from an arbitrary slot inside the resident window page, at the window row stride. Wanted: a tilize taking a source address and row stride, with no CB pop. | 153700 (HEAD) | 122700 (shared with the row above; not separable) | kernels/conv2d_nhwc_compute.cpp:359 (`RsTilize`; unpack-pointer move at :372) |

### Summary
All 3 ideas were measured, plus their option menus. 2 graduated: rowstream (whole K + panel dedup + resident weights) and the first-fill split. 1 converged duplicate (kcol_dedup) was superseded. conv2d-008 went 153.7 → 122.7 µs (−20%), with wins on 020, 045, 032, 047, 013, 034 and 043, and no guard-set regression. The 83.2 µs bar is still not met: the matmul now runs near FPU peak, and the remaining gap is tilize / untilize compute-thread time plus fill-read contention.

## Perf 1 (tournament 3 — conv2d-017 focus, latency-bound Panoptic-DeepLab)
- Date: 2026-11-28. A third fan-out perf tournament (HEAD 4ab0dd1). `SUPPORTED` is unchanged.
- **Focus:** conv2d-017 (PERF FOCUS priority 1): (1,32,64,256) → 1024, 1×1; bf8 act / weight / out; TILE in and out; BLOCK_SHARDED; fp32 DEST, LoFi, no bias. Bar 13.72 µs (tt-metal's time).
  - Also targeted: 015 (priority 2, 3×3, bar 34.7) and 014 (priority 3, bar 23.3).
- **Result:** every focus cell now meets its bar, with output bit-identical to baseline or at identical PCC / rel-RMS.

  | Cell | Before (µs) | After (µs) | Bar (µs) | PCC / rel-RMS (after) |
  |---|---|---|---|---|
  | 017 | 23.2 | **11.9** (−49%) | 13.7 ✓ | 0.99983 / 0.0201 |
  | 015 | 41.7 | **29.0** (−31%) | 34.7 ✓ | bit-identical |
  | 014 | 24.0 | **15.3** (−36%) | 23.3 ✓ | 0.99976 / 0.024 |

- **Measurement:** device kernel ns via `--profile`, one fresh run per point. Contested cells were re-measured as 3 alternating old / candidate pairs on chip 0.
  - Ablation: `perf_experiments/_r2_tools/ablation_r3.patch` (temporary stub switches, not in the op). It adds `ABL_AREAD` for the tile-direct A copy.

### Measured breakdown (HEAD 4ab0dd1)
- **017 plan:** tiles regime, bm=1 × bn=32 × bk=8, one K-block. 64 units on the first 64 cores, row-major over the 11-wide grid, which has nothing to do with the 8×8 shard grid. A single injector multicasts the whole weight (278 KB) once.
- **Cumulative peel** (payload stubbed, synchronization kept), µs:
  - 017: full 23.1 → −output write 19.2 → −A reads 18.9 → −weight DRAM read 12.5 → −weight multicast 4.3 → −matmul 2.3.
  - 014: 24.0 → 23.6 → 23.0 → 15.3 → 5.2 → 1.3.
  - 015: 41.7 → −write 41.3 → −weight read 27.6 → −weight multicast 16.7 → −fill 16.4 → −untilize 16.2 → −tilize 14.3 → −matmul 6.9.
- **017 zones:** reader_w_mcast p50 10.7 / max 14.1 µs. Then compute ≈4.6 µs and the output write ≈4.6 µs, fully serial (one weight step, whole-unit output CB).
- **Ranked:**
  1. Weight delivery: one injector reads the whole block from DRAM and multicasts it to 64 cores. 14.7 / 18.4 / 25 µs on 017 / 014 / 015.
  2. Output write to remote shards / DRAM, serial after compute: 3.9 µs on 017.
  3. Matmul: 2–7 µs.
- **Roofline:** no DM ceiling was needed. The single injector's throughput (6.4 µs for 278 KB from DRAM, ≈33 GB/s for the multicast) is the bound, not the NoC or DRAM.

### Portfolio and verdicts (HEAD → candidate, µs; chips 1–3)

| Idea | Verdict | 017 | 014 | 015 | Domain / notes |
|---|---|---|---|---|---|
| **block2d**: tt-metal 2D split of the BLOCK shard grid | **WIN** | 23.2 → 11.9 | 24.0 → 15.4 | n/a (window regime) | 016 21.6 → 15.3. Inexpressible on the window regime, interleaved input, HEIGHT (one column). Option menu below. |
| **weight_pipeline**: finer weight steps + every step its own slot + injector's writer reads DRAM + early ack + rectangular receiver set | **WIN** | 23.2 → 14.5 | 24.0 → 16.9 | 41.6 → 28.9 | 043 −8%, 037 −8%, 044 −9%; 002 flat. |
| weight_multi_injector: G injectors, serial chain of linked multicasts | WIN, superseded | 23.2 → 19.5 | 24.0 → 19.4 | 41.7 → 29.8 | 035 80 → 58. Measured regressions: 018 +20–24%, 039 +4.5%, and the resident-weight broadcast 032 +6%. |

**block2d option menu (017):**
- The A side gathers, rather than multicasting along the row: rr 19.0, rm 19.3, mr 39.7, mm 41.6 µs. Eight concurrent row senders are 2–4× slower.
- Staging A per peer shard (one read per peer instead of per (row, peer)): rrs 15.8, rms 11.8 µs.
- Splitting the gather across both RISCs / NoCs: rms2 11.6 µs.
- An L1-sharded output (rms2_local) measured 8.7 µs. The golden runner allocates DRAM-interleaved output, so that number is not this cell.
- **Weights:** the column multicast beats per-core DRAM reads, which took 9–10 µs with 80 cores reading.
- **Row-group split** (n_parts):
  - the pure N split regressed 016 to 34.2 µs and 014 to 19.0;
  - choosing n_parts by the fewest tiles received per core gives 016 15.3 and 014 15.4, and picks the pure N split on 017.

**weight_pipeline option menu (017):**
- N-chunks alone: flat (23.1).
- Rectangular receiver set alone: flat (23.5).
- Rectangular set + bn=8: 18.4.
- Adding depth 4 and writer-side injector reads: 15.6.
- Adding early ack: 14.5.
- bn=16: 16.3; bn=4: 18.2. K-chunks at bn=32: flat (24.1 / 23.8). A rotating injector: 16.5.

**Conflict resolution:**
- block2d supersedes the other two on the BLOCK tile-direct cells (017, 014, 016).
- weight_pipeline and multi_injector rewrite the same weight-delivery stage. Combining them via a rotating injector measured worse (16.5 vs 14.5 µs).
- weight_pipeline graduated: wider wins, no raw NoC, fewer regressions. multi_injector is recorded and not graduated.

### What graduated

**weight pipeline** (commit 2a4aeac). Applies to every per-step weight-multicast plan.
- **Chunking:** a single weight step of ≥ 256 KB with one unit per core is split into 4 N-chunks (each ≥ 8 tiles wide) or else 4 K-chunks. Units are assigned n-block-aligned.
- **Slots and DRAM reads:** depth = number of steps where that fits L1. The injector's BRISC reads every step from DRAM (step 0, then the first window fill, then the rest) and hands each to the NCRISC with a 16 B token (cb 14). The NCRISC only multicasts.
- **Early ack:** receivers ack right after issuing their A reads.
- **Rectangular receiver set:** when the units leave a ragged row-major prefix of the grid, they are placed on a rectangle.
- **Carve-outs, both measured regressions:**
  - rectangle placement on HEIGHT_SHARDED input: 018 84 → 104–108 µs;
  - chunking a step under 256 KB: 044 9.8 → 11.2, 033 7.4 → 8.5.
- **Inexpressible:** writer-side reads when the steps outnumber the slots (several units per core) or there is a bias K-block. Those plans keep the reader-side reads.
- The `TT_WP_*` experiment knobs are deleted: one path.
- New zones: `writer_wl_reads`, and the opt-in `reader_w_recv_early`.

**block2d regime** (commit 07f4db7). Applies to every tile-direct cell (1×1 / s1 / unpadded, TILE in + out) on BLOCK_SHARDED input.
- **Split:** core (r, c) computes M-tiles of shard row r × an N-slice over the full K. The row-group split (m_parts × n_parts) is chosen to minimize the tiles each core receives.
- **A side:** each peer's shard rows are read whole into a staged cb_a. NCRISC on NoC1 reads its own shard and the peers to the east; BRISC on NoC0 reads the peers to the west.
- **Weights:** the top-row core of each column reads the column's slice and multicasts it down the column, followed by a semaphore.
- **Output:** compute packs one tile-row at a time, and NCRISC writes it out through the output accessor, so any output placement works.
- **Kernels:** `kernels/conv2d_nhwc_b2d_{reader,writer,compute}.cpp`; host side `_block2d_plan` / `_block2d_program`.
- **Carve-outs (inexpressible):** column-major shard orientation, a non-rectangular shard grid, or a footprint over the L1 budget. These fall back to the 1D tile-direct plan.
- **Untested, still on the path:** ragged K (shard width × columns > K tiles; the code handles it) and WIDTH_SHARDED does not apply (not BLOCK).
- **Tests:** `test_conv2d_nhwc_tile_direct.py` now expects `block2d` for BLOCK input. Two cases were added: bf16 / HiFi2 / 16-bit DEST with C_out = 100 (unaligned), and bf8 + ReLU on a 6×10 ragged grid with n_parts = 3.
- **Zones:** `b2d_a_gather`, `b2d_a_west_wait`, `b2d_out_write`, `b2d_w_read`, `b2d_w_send`, `b2d_a_west`, `b2d_w_wait`, `b2d_wait_inputs`, `b2d_matmul`.

**Deleted:** nothing beyond the experiment knobs. The 1D tile-direct path still serves HEIGHT, WIDTH, interleaved and the carved-out BLOCK cells.

### Whole op and guard set
All 47 golden cells, one profiled run each on chip 0: HEAD 4ab0dd1 vs final. Changes beyond ±2.5% (µs):

| Cell | Before | After | Change |
|---|---|---|---|
| 017 (focus) | 23.2 | 11.9 | −49% |
| 016 | 24.2 | 15.3 | −37% |
| 014 | 24.0 | 15.3 | −36% |
| 015 | 41.7 | 29.0 | −31% |
| 044 | 9.6 | 8.8 | −9% |
| 043 | 87.8 | 79.9 | −9% |
| 037 | 35.4 | 32.5 | −8% |
| 018 | 87.7 | 84.1 | −4% |
| 009 | 109.9 | 106.3 | −3% |

**No-regression check.** Flags were re-measured as 3 alternating pairs; medians, old vs final:
- 030: 122.9 vs 125.0 (+1.7%, spread 119–133);
- 041: 20.55 vs 20.76 (+1%);
- 005: 998 vs 993;
- 036 (flagged after the pipeline step): 75.5 vs 70.9.

All are noise. 012 is a HEIGHT tiles cell that neither graduation touches; its 18–22 µs jitter is known.

**Golden and unit tests:** golden 63/63 after each graduation and on the final commit. Unit directory 241 passed, 58 skipped before block2d; `test_conv2d_nhwc_tile_direct.py` 7/7 after it.

### Remaining headroom on 017 (11.9 µs vs 1.6 µs roofline)
- Inputs are in place by ≈3–5 µs: A gather p50 1.1 µs, weight read 1.6 µs plus the column send 1.1 µs.
- The matmul is 3.0 µs.
- NCRISC's output drain to DRAM is the tail: `b2d_out_write` p50 6.2 / max 9.4 µs, kernel max 11.7 µs.
- An L1-sharded output measured 8.7 µs, but the cell's output is DRAM.
- **Next lever:** split the output drain across both RISCs / NoCs, or write it in whole tile-rows per bank.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::matmul_block | capability | in0 is read at consecutive tile indices from a row-major [m][k] block (`in0_index++` per K step). There is no in0 index functor or stride, so it cannot read A staged per peer shard ([c'][i][kl]), where K step k of row i is tile (k / sk)·mr·sk + i·sk + k % sk. That staging makes the gather one NoC read per peer instead of one per (row, peer). Same gap as tournament 2's rowstream row. | 15788–19259 (helper row-major A layouts rrs / rr / rm, conv2d-017) | 11598 | kernels/conv2d_nhwc_b2d_compute.cpp:60 (justification at :8) |
| ttnn.Mcast / dataflow_kernel_lib McastArgs | capability | The helper is one sender per receiver group, with a receiver-ready handshake on every step. block2d needs one single-shot multicast per grid column, all columns at once (nx injectors), into a CB that is free at program start, so there is nothing for the handshake to protect. Wanted: a "single-shot, no-handshake" multi-group mode (one sender per group, groups = grid columns). The helper path was not built for this; the measured alternatives were per-core weight reads (rr / rrs 15.8–19.0 µs) vs the raw column multicast (rms 11.8). | not built (per-core reads: 15788) | 11782 | kernels/conv2d_nhwc_b2d_writer.cpp:72 |

### Summary
All 3 ideas were measured, with their option menus. 2 graduated:
- **weight pipeline:** the one path for every per-step weight-multicast plan;
- **block2d:** the one path for tile-direct convs on BLOCK_SHARDED input.

1 (multi-injector) was a win but superseded, since it conflicts with the pipeline on the same stage. conv2d-017 went 23.2 → 11.9 µs, now under tt-metal's 13.7, and 015 and 014 also meet their bars. 016, 043, 037 and 044 are faster too, with no guard-set regression.
