# Operation Requirements: aten_conv2d

## Definition
- **Formula**: `out[n, o, y, x] = bias[o] + Σ_{c < I/G, i < kh, j < kw} w[o, c, i, j] · xp[n, g·(I/G) + c, y·s_h + i·d_h,
  x·s_w + j·d_w]`, `g = o // (O/G)`, `xp` = x zero-padded by `p_h` rows above and below and `p_w` columns left and right.
  bfloat16: exact products summed in float32, rounded to bfloat16 once (torch's own order, the conv rounded and then
  the bias added in bfloat16, is within the bound too). float32: float32 accuracy (torch on the CPU, a GPU with TF32
  off).
- **PyTorch Reference**: `torch.nn.functional.conv2d(x, w, bias, stride, padding, dilation, groups)` on the CPU
  (`eval/golden_tests/aten_conv2d/helpers.py::pytorch_aten_conv2d`), i.e. `aten::convolution` with `transposed=False`
  and two spatial dims, which torch-tt on ttnn's `convolution` kernel will call.
- **Import Path**: `from ttnn.operations.aten_conv2d import aten_conv2d, aten_conv2d_prepare_weight`
- **Function Signatures** (fixed; torch-tt on ttnn calls exactly these):
  - `aten_conv2d_prepare_weight(weight, *, groups=1, kernel_size=None) -> Conv2dWeight`. `weight` holds torch's
    `[O, I/G, kh, kw]` on the device, as that 4-D tensor or as its row-major storage `[O, I/G·kh·kw]` (2-D;
    `kernel_size=(kh, kw)` required). TILE, DRAM interleaved, bfloat16 | float32. torch-tt calls it once per weight
    and caches the result; the result serves every call with that weight and groups, whatever x's N / H / W and the
    stride / padding / dilation.
  - `aten_conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None) ->
    ttnn.Tensor`. x `(N, C, H, W)` TILE, DRAM interleaved, bfloat16 | float32, its tile padding garbage (never data);
    `weight` the Conv2dWeight; `bias` `[O]` TILE (row 0 of its tiles; the rest garbage) or None; stride / padding /
    dilation int or (h, w), padding symmetric per dim. Returns `(N, O, H_out, W_out)` TILE, x's dtype, DRAM
    interleaved, **zeros in its tile padding**.
- **Errors**: ValueError for a malformed call (what torch rejects; see `aten_conv2d.py::canonical_inputs` /
  `validate`). NotImplementedError (`UnsupportedAxisValue` / `ExcludedCell`) for a well-formed call outside
  SUPPORTED / EXCLUSIONS or a placement outside TARGET: torch-tt then keeps its composite for that call. Keep both.
- **Users** (the shapes the golden suite carries): SDXL UNet at 1024² batch 2 — 3x3 stride 1 at (2,320,128,128),
  (2,640,64,64), (2,1280,32,32); the up blocks' concatenated inputs (C 2560 / 1920 at 32x32, 960 at 64x64, 640 at
  128x128); stride-2 downsamplers; 1x1 shortcuts; conv_in 4→320, conv_out 320→4. SDXL VAE decoder at 1024²:
  (1,512,128..256), (1,256,512,512), (1,128,1024,1024), conv_out to 3 channels. torch-tt's own goldens: PyTorch's
  OpInfo `nn.functional.conv2d` samples (tiny, values in [-9, 9], bfloat16 and float32).
- **Layout decision (with the user)**: NCHW in and out, converted INSIDE the op's own program (ideally overlapped with
  compute). Converting outside costs 30–115 % of the op per direction; keeping tensors NHWC between ops is out of scope.
- **Accuracy bar since 2026-12-04** (the user's policy; supersedes the bfloat16 / float32 accuracy wording of the
  formula above, the **Precision contract** below and every exactness statement in this file, completed sections
  included): the tt-ops-gen pipeline defaults, as `helpers.py` now gates them (`eval/metrics.py`
  `default_tolerance(dtype, fp32_dest_acc_en=True)`, as `check_output` does): bfloat16 PCC ≥ 0.995 / relative RMS
  ≤ 0.04, float32 PCC ≥ 0.999 / relative RMS ≤ 0.01. No per-element T bound and no relative-RMS 0.0026 gate: HiFi2
  with fp32 accumulation is the bfloat16 standard (math fidelity is a perf lever). float32 at the default float32
  tolerance: fp32 accumulation on the matrix unit is fine (TF32-grade operands pass), no vector-unit path;
  `test_float32_identity_keeps_low_bits` now checks a float32 identity conv at that row (no bit-exactness). Still
  required: the contract (shape, dtype, TILE), finite values, zeros in the output's tile padding, NaN input padding
  never read as data, no host round trip, one program per call. Hardware limits (subnormals flushed, a bfloat16 NaN /
  -0.0 through the packer) are not misses.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **SUPPORTED is a rectangle**: every new axis value must work with every value already supported, not only on the golden cells that name it.
> **One device program per public call — both entry points.** `aten_conv2d` dispatches exactly one program per call
> (the NCHW conversion lives inside it); `aten_conv2d_prepare_weight` dispatches exactly one program per weight. No
> stock ttnn op (permute / reshape / pad / tilize / to_layout / matmul …) and no host round trip in either entry. The
> golden helper enforces the host part mechanically: inside both calls every device→host read (`ttnn.to_torch`,
> `ttnn.from_device`, `Tensor.cpu`, `Tensor.to_torch`) raises `HostRoundTripError`.
> **Precision contract**: HiFi4, `fp32_dest_acc_en=True`, partial sums kept in float32 (the adopted core's default and
> `UnpackToDestFp32` partials). Never lowered for speed: the golden bfloat16 relative-RMS gate (≤ 0.0026) catches HiFi2
> and bfloat16 partial sums (≥ 0.0029); float32 sums rounded once give 0.0017.
> **Golden suite**: `eval/golden_tests/aten_conv2d/` (27 hand-pinned LOOSE_CASES + 2 numerics tests; ids start
> `x<N>x<C>x<H>x<W>_w<O>x<I/G>x<kh>x<kw>_s.._p.._d.._g..`, the `label` of each case is in feature_spec.py). Run a slice
> with `scripts/run_safe_pytest.sh eval/golden_tests/aten_conv2d/ -k "<id part>"`. The big SDXL / VAE cells take seconds
> each on the host (inputs, CPU reference); the suite runs in a few minutes.

**Gap coverage (`TARGET − SUPPORTED` → refinement).** INVALID is empty; no TARGET value is omitted.

| Axis | Missing values | Refinement | Golden / numerics cells it turns on |
|------|----------------|------------|-------------------------------------|
| `io_format` | nchw (the only value: the ATen entry) | 1 | the 23 bfloat16 cases + `test_prepared_weight_reused_across_call_sites` |
| `dtype` | float32 | 4 | the 4 float32 cases + `test_float32_identity_keeps_low_bits` |
| every shape facet, `bias_mode`, `layout` | — (Phase 0 SUPPORTED already lists every TARGET value) | — | — |

29 `xfail_expected` at Phase 0 = 27 golden + 2 numerics.

### [x] Phase 0 — Adopted conv2d_nhwc core (no ATen entry yet)

- **Adopted from**: `origin/ipotkonjak/conv2d-opgen-op` at `9cb3da9589e` (tag `conv2d-eval/after-perf-round-3`), the
  tt-ops-gen run of `conv2d_nhwc` generated on this clone's base `933469be6f6`: Phase 0 + 7 refinements + 3 perf
  tournaments (`changelog.md` keeps that history). Copied unchanged except the kernels' `#include` paths
  (`operations/conv2d_nhwc/kernels/` → `operations/aten_conv2d/kernels/`): `conv2d_nhwc.py` (the NHWC entry
  `conv2d_nhwc()`, the HOST weight / bias preparation `prepare_conv2d_weights()` / `prepare_conv2d_bias()`,
  `conv_geometry()`, and its own NHWC registry), `conv2d_nhwc_program_descriptor.py` (plan solve + program), `kernels/`,
  `op_design.md` (its design, with an adoption header), `l1_ledger.md`. The core reads NHWC activations (ROW_MAJOR or
  TILE; DRAM interleaved or L1 sharded), takes host-prepared weights in its banded tap-strided K layout, and writes NHWC.
  It is module-internal: nothing in torch-tt calls it.
- **New (this phase)**: `aten_conv2d.py` — the public entry points with their final signatures, `Conv2dWeight`, the
  ATen registry (INPUT_TAGGERS over `canonical_inputs(x_shape, w_shape, stride, padding, dilation, groups)`, SUPPORTED,
  EXCLUSIONS, validate()), the ValueError contract; `probes/phase0_core_probe.py` (the core on every golden case,
  judged by the golden check, and timed).
- **SUPPORTED io_format**: `[]` — both entry points validate and then refuse (UnsupportedAxisValue). The ATen form
  needs NCHW I/O and device-side weight preparation, which the core does not have (it is NHWC with host-prepared
  weights). `aten_conv2d_prepare_weight` is validation + metadata only (`Conv2dWeight.tensor = None`).
- **SUPPORTED dtype**: [bfloat16]. float32 goes through the matrix unit's 19-bit source registers: the probe measures
  2.8e-4 – 1.25e-3 T against the float32 bound 9.5e-7 T (2^-20) on all 4 float32 cases (rel RMS 0.0011).
- **SUPPORTED layout**: [TILE]; **bias_mode**: both; every value of kernel_mode, stride_mode, conv_padding,
  dilation_mode, groups_mode, channel_alignment, spatial_alignment — the facets the core passes on the golden shapes.
- **Probe** (`probes/phase0_core_probe.py`, chip 2 of bh-lb-14, the golden bounds, x NHWC with NaN in its tile
  padding): all 23 bfloat16 cases pass with TILE input/output except `unet_up0_cat2560_3x3` (2,2560,32,32) 3x3: the
  TILE-input plan overflows L1 (`Statically allocated circular buffers … grow to 1579392 B which is beyond max L1 size
  of 1572864 B`; the host budget misses ~6.5 KB); with ROW_MAJOR input it passes. Worst |err| 0.0035 T (conv_in, bound
  0.0078 T); rel RMS 0.00112 – 0.00172 (bound 0.0026); PCC ≥ 0.9999985.
- **Golden baseline**: 0 / 29 pass (29 `xfail_expected`, 0 loud; `verify_supported` clean).
- **Perf baseline** (the core, NHWC, HiFi4 + float32 accumulation, µs per call by trace replay: device time plus the
  per-program dispatch; chip 2 of bh-lb-14, 110 cores; GMAC counts the real MACs; util = against the HiFi4 peak
  110 × 512 MAC/cycle × 1.35 GHz = 76 TMAC/s):

  | Case (golden label) | GMAC | RM in/out | TILE in/out | Note |
  |---|---|---|---|---|
  | unet_l2_3x3 (2,1280,32,32) 3x3 | 30.2 | 4754 | 4750 | util 0.08 — 7.3x L0 at equal MACs |
  | unet_up0_cat2560_3x3 (2,2560,32,32)→1280 | 60.4 | 9529 | L1 overflow | |
  | unet_up0_cat1920_3x3 (2,1920,32,32)→1280 | 45.3 | 7251 | 7052 | |
  | unet_up0_shortcut_1x1 (2,2560,32,32)→1280 | 6.7 | 291 | 476 | |
  | unet_l0_3x3 (2,320,128,128) | 30.2 | 650 | 625 | util 0.61-0.64 |
  | unet_down0_s2 (2,320,128,128) s2 | 7.5 | 305 | 324 | |
  | unet_l1_3x3 (2,640,64,64) | 30.2 | 796 | 814 | util 0.50 |
  | unet_shortcut_1x1 (2,320,64,64)→640 | 1.7 | 89 | 78 | |
  | unet_up1_cat960_3x3 (2,960,64,64)→640 | 45.3 | 1292 | 1484 | |
  | unet_up2_cat640_3x3 (2,640,128,128)→320 | 60.4 | 1258 | 1895 | |
  | unet_conv_in (2,4,128,128)→320 | 0.4 | 279 | 134 | output-write bound (21 MB) |
  | unet_conv_out (2,320,128,128)→4 | 0.4 | 460 | 678 | input-read bound (21 MB) |
  | vae_512_128 (1,512,128,128) | 38.7 | 750 | 987 | |
  | vae_512_256 (1,512,256,256) | 154.6 | 3325 | 3832 | |
  | vae_256_512 (1,256,512,512) | 154.6 | 3039 | 3169 | |
  | vae_128_1024 (1,128,1024,1024) | 154.6 | 2705 | 5401 | TILE I/O doubles it |
  | vae_conv_out (1,128,1024,1024)→3 | 3.6 | 1711 | 3952 | 268 MB in: read floor ~0.6 ms |

  The earlier adopt evaluation measured, same method: L0 649, s2 245, L1 670 (TILE 813), L2 4804, 1x1 89, conv_in
  340, conv_out 272, VAE 512²·256 3038, VAE 1024²·128 2830 µs. Host time of an eager call (the Python plan solve
  in `conv2d_nhwc_program_descriptor.py` on every call, plus dispatch): 1.4 – 33 ms (wall of a synchronized eager call
  − trace, median of 5; ~10 ms on the UNet shapes), 5 – 25 ms in the evaluation.

### [x] Refinement 1 — The ATen entry: NCHW in and out inside the op, weights prepared on the device, the [O] bias

**Goal**: add `"nchw"` to `SUPPORTED["io_format"]`, over the whole Phase 0 rectangle (bfloat16 × every shape facet ×
bias / no bias). That is:
- `aten_conv2d_prepare_weight` becomes ONE device program (its own kernels via `ttnn.generic_op`) that reads the
  caller's torch-layout weight and writes the op-owned layout into `Conv2dWeight.tensor`. Both input forms: 4-D
  `[O, I/G, kh, kw]` TILE (each (o, c) slice is the kh×kw corner of its own tile; the rest of the tile is garbage) and
  2-D `[O, I/G·kh·kw]` TILE (garbage in the padding when O or I/G·kh·kw is not a multiple of 32). Today's op-owned
  layout is the banded, tap-strided K layout of `conv2d_nhwc.prepare_conv2d_weights` (op_design.md "Prepared tensor
  layouts"); you may change it. It may depend only on the weight, its dtype and groups (it does today: `e_act` from the
  dtype, `gather_align` from the input placement, which the ATen entry fixes to TILE DRAM).
- `aten_conv2d` reads x's NCHW tiles and writes NCHW tiles, in its one program, feeding the adopted core's gather →
  tilize → K-blocked matmul. x's tile padding (H, W not multiples of 32) is garbage: never read it as pixels (padding
  taps read zeros). The output's tile padding must be zeros.
- `bias` is the caller's `[O]` TILE tensor: use only the O values of row 0 of its tiles (the other 31 rows and the
  columns past O are garbage: NaN in the golden suite). Add it in float32. The core folds the bias in as an extra
  K-tile whose rows 1..31 must be zero — build that tile on the device from row 0 (a few hundred bytes per call), or add
  the bias in the epilogue.

Cells this turns on (24): the 23 bfloat16 golden cases — torch-tt's samples `opinfo_s2_p2`, `opinfo_groups2`,
`opinfo_dilated`, `opinfo_wide_kernel`; `nonaligned_45x77`, `unet_l2_896x1152`; every SDXL UNet and VAE case — and
`test_regression.py::test_prepared_weight_reused_across_call_sites` (one prepared weight, three images / strides /
paddings).

**Verifier notes**:
- **Scheme-change.** The core's activation side is NHWC (a pixel's channels contiguous: the window cache, the
  tap-strided K slots, the 64-B-aligned gathers). NCHW TILE holds one channel's 32x32 (h, w) block per tile. One way that
  keeps the core: per input row band, gather row r of 32 channel tiles into one tile (rows = channels, columns = 32 w —
  face-row copies in L1), transpose it on the matrix unit (`transpose_wh`) into a 32 w × 32 c NHWC tile, and feed the
  core's existing TILE-input path (it untilizes NHWC tiles into the window: `in_tiled`, R12 of the source op); on the
  output side, transpose each pixel × channel output tile and regroup its rows into channel-plane tiles before the
  write. A channel-major GEMM (Out[o, p] = W[o, k] · Xcol[k, p]) avoids the output transpose but needs element-granular
  tap shifts inside tiles. Your call; record it in op_design.md.
- **Build it performantly** (the perf refinements tune this path, they must not rebuild it): the conversion overlapped
  with the matmul, both NoC halves batched, the full grid. Measure every perf case of the Phase 0 table through the ATen
  entry and record them in changelog.md: they are the baselines of Refinements 2 and 5. The NCHW conversion should cost
  at most ~15 % over the best of the core's two NHWC times (not gating here).
- **Known core limit**: the TILE-input plan overflows L1 at C = 2560 (Phase 0 probe). `unet_up0_cat2560_3x3` is one of
  the 24 cells: the NCHW path's plan must fit L1 there (the host budget in `select_plan` / `_cb_layout` must count every
  CB the program allocates).
- **Host round trips**: none, in either entry (the golden helper raises `HostRoundTripError` on any device→host read
  inside them). No per-call upload either: anything constant belongs in the prepared weight or a plan-time cache.
- `Conv2dWeight` is yours to extend (device-side fields); its constructor keyword names and `shape` /
  `out_channels` / `in_channels_per_group` / `kernel_size` / `groups` / `dtype` stay (the golden axes.py reads
  `weight.shape`).
- Add a unit test under `tests/ttnn/unit_tests/operations/aten_conv2d/`: a second call with the same shapes adds no
  program-cache entry and dispatches one program; and one per weight form (4-D / 2-D) of the preparation.

**Done when**: the 24 cells pass; the 4 float32 cells and `test_float32_identity_keeps_low_bits` still xfail (dtype);
`verify_supported` reports no loud category; the unit tests above pass; the ATen-entry times of the Phase 0 perf table
are in changelog.md.
**Outcome**: 24 / 24 cells pass (golden 24 passed / 5 xfailed), unit tests added (prepare 4-D / 2-D bit-exact, one cached
program per call). Built as one program of three phases (NCHW → NHWC tile scratch, the core unchanged, NHWC → NCHW,
whole-tile transfers, grid barriers) after the per-fill in-L1 conversion measured 2.5–7.7× the core (DRAM-transaction
bound). Now 1.04× the core on the 32×32 large-K cells, 1.4–1.9× on the compute-bound SDXL / VAE cells, 1.7–4.4× on the
small / DM-bound ones (changelog table): the conversion phases are DRAM-bound (~250 GB/s) and not overlapped with the
core. Next: overlap them (per-band readiness flags, or tall channel-chunked NCHW windows) — Refinement 5's scope.

### [x] Refinement 2 — Speed up the 32x32 large-K regime (C ≥ 1280): L2 and the up block's concatenated inputs

**Type**: perf

**Goal**: the UNet's 32x32 level runs ~15 convs with C ≥ 1280 per denoising step, and the core runs them ~7x slower
than shapes with the same MACs (Phase 0 table). Bring them to MAC-proportional time, bfloat16, through the ATen entry:

| Golden case | GMAC | Phase 0 core (best of RM / TILE) | Target (ATen entry) |
|---|---|---|---|
| unet_l2_3x3 (2,1280,32,32) 3x3 (`attention: PERF FOCUS` 1) | 30.2 | 4750 µs | ≤ 800 µs (util ≥ 0.5) |
| unet_up0_cat2560_3x3 (2,2560,32,32)→1280 (PERF FOCUS 2) | 60.4 | 9529 µs (RM) | ≤ 1600 µs |
| unet_up0_cat1920_3x3 (2,1920,32,32)→1280 | 45.3 | 7052 µs | ≤ 1200 µs |
| unet_up0_shortcut_1x1 (2,2560,32,32)→1280 | 6.7 | 291 µs (RM) | ≤ 200 µs |
| unet_l2_896x1152 (2,1280,28,36) 3x3 (golden-only, non-aligned) | 29.7 | (same regime) | report |

Measure the ATen-entry baseline first (Refinement 1's changelog entry); targets are device time per call.

**Verifier notes**:
- **Bound (Phase 0 plan, `TT_CONV2D_NHWC_LOG_PLAN=1`)**: for L2 the core picks regime `window`, `block_m_tiles=1`,
  `block_n_tiles=8`, `block_k_tiles=2`, `weight_mcast=False`, 181 K-blocks per unit: every 32-pixel m-block streams its
  8-tile weight column over all K = 11520 from DRAM. With M = 2048 pixels that is ~64 full reads of the 29.5 MB weight
  (~1.9 GB, ~4.7 ms at ~400 GB/s) — the measured time. The L0 / L1 plans use `weight_mcast=True` and 2-3 tile-row
  m-blocks. Confirm by ablation (/perf-measure), then cut the weight traffic: weight reuse across M (a 2-D core grid
  that multicasts a weight panel along M, the core's `weight_mcast` / read-once machinery, larger m-blocks), split-K
  over cores with a float32 combine, or both. Weights read once cost ~70 µs; the compute floor at HiFi4 is ~400 µs.
- Levers in `ttnn/ttnn/operations/examples/master.md`: weight multicast / read-once, 2-D block split, split-K,
  `trid_double_issue`, `bank_stagger`, `noc_placement`.
- Precision contract unchanged (HiFi4, float32 partials, float32 split-K combine). No SUPPORTED change.

**Done when**: measured device time improves on the four perf cases, meeting the targets or recording SOL / measured /
gap in changelog.md with the bound classified; the golden suite stays green; no regression across one representative
per kernel path (a 128x128 case, a 1x1, a stride-2, conv_in, a non-aligned case, a VAE case).
**Outcome**: device µs (profiler, chip 2) L2 4912 → 792 (target ≤ 800 ✓), cat1920 ~7320 → 1155 (≤ 1200 ✓), cat2560
~9700 → 2040 (≤ 1600 ✗, 1.28×), up0 1x1 540 → 540 (≤ 200 ✗, plan unchanged), l2_896x1152 8916 → 2119 (trace).
Confirmed weight-DRAM bound (weight reads stubbed: 4912 → 1030); built an n-grouped weight multicast (2-D grid: M within
a band of grid rows, N across bands, rotating injectors per band; regime R13) gated to plans where no whole-N multicast
fits, its own L1 profile (exact NCHW scratch, one-batch fill ring), and a progressive first window fill. Bound now:
L2 / cat1920 compute (matmul + tilize) plus the serialized NCHW phases A / C and the stage-0 fill; cat2560 its three
window fills (10 groups re-read the activation, DRAM-bound, the later two serialized by the one window page that fits);
the 1x1 the NCHW phases alone (A + C ≈ 210 µs). Next: multicast each window fill down the column of cores sharing an
m-block (one-row groups make it a rectangle), channel-chunked windows to free the C-wide window's L1, Refinement 5's
overlap of the NCHW phases — not done here: each is a new protocol beyond this refinement's weight-reuse scope.

### [x] Refinement 3 — Host plan caching: an eager call under 1 ms of host time for a repeated shape

**Type**: perf

**Goal**: torch-tt on ttnn runs eagerly: every `aten_conv2d` call pays the host plan solve
(`conv2d_nhwc_program_descriptor.py`: extent search, CB layout, descriptor build) — 3 – 25 ms per call at Phase 0,
more than the device time of most SDXL convs. Make a repeated call (same x shape / dtype, same Conv2dWeight, same bias
presence, stride / padding / dilation / groups / memory_config) cost **well under 1 ms of host time** (target ≤ 0.3 ms):
cache the solved plan and the program descriptor per call signature, and on a hit only patch the runtime arguments
(buffer addresses) and dispatch. The first call of a signature may stay slow. `aten_conv2d_prepare_weight` is out of
scope (once per weight).

**Verifier notes**:
- Measure host time as the wall time of the Python `aten_conv2d(...)` call returning, median of 20 back-to-back calls
  after 2 warm-up calls, the program already cached, no `synchronize_device` inside the loop (the dispatch is
  asynchronous); report it for unet_l0_3x3, unet_l2_3x3, unet_conv_in and vae_128_1024 before and after. Keep the
  measurement as a unit test under `tests/ttnn/unit_tests/operations/aten_conv2d/` with a generous bound (≤ 1 ms).
- The cache key must include everything the plan reads (shapes, dtypes, the prepared weight's layout parameters, the
  device grid) and nothing that changes per call (buffer addresses). A call with a different signature must never hit
  a stale plan: add a unit test that alternates two signatures sharing one prepared weight and checks both outputs.
- Validation stays per call (ValueError / NotImplementedError contract) but must be cheap: no tensor reads, no
  re-derivation of the geometry on a hit.
- Device time must not regress (the program is the same).

**Done when**: the repeated-call host time is ≤ 1 ms on the four cases (target ≤ 0.3 ms), recorded before / after in
changelog.md; the unit tests above pass; the golden suite stays green.
**Outcome**: repeated-call host time (median of 20 after 2 warm-ups) unet_l0_3x3 23.97 → 0.122 ms, unet_l2_3x3
17.42 → 0.124 ms, unet_conv_in 20.21 → 0.121 ms, vae_128_1024 98.10 → 0.123 ms. Buffer addresses moved to the
kernels' common runtime args. A per-signature `NchwProgram` cache (key = shapes / dtypes / placements, the prepared
weight's layout, conv params, device id + grid, plan env knobs) patches only that list on a hit, and the descriptor
hash is memoized. Device time is unchanged within ±2 %. The hit is now bound by `generic_op` itself (~75 µs: the C++
descriptor copy + runtime-arg copy + enqueue for 110 cores × 3 kernels) and the 3 per-call allocations (~21 µs). Next:
a C++-side descriptor reuse (pass the cached ProgramDescriptor without the per-call copy), or a single scratch
allocation for xs + ys. Not tried: both are framework / allocator work for < 0.1 ms, already 2.5× under the 0.3 ms
target. Finding: x (1,1280,16,16) at stride 2 with a 1280→1280 3×3 weight fails the plan solve (pre-existing, see
changelog).

### [x] Refinement 4 — float32 to float32 accuracy

**Goal**: add `ttnn.float32` to `SUPPORTED["dtype"]` with float32 accuracy: every element within 2^-20 T (T =
conv(|x|, |w|) + |bias|), PCC ≥ 0.999999, and the identity test bit-exact — across the whole rectangle (every shape
facet, bias / no bias, the ATen entry and the 2-D / 4-D weight forms).

Cells this turns on (5): `opinfo_s2_p2_f32`, `opinfo_defaults_f32` (torch-tt's float32 goldens, judged against GPU
goldens at rtol 1.3e-6, atol 1e-5), `f32_k2880` (K = 2880), `f32_s2_33x33` (stride 2, non-aligned, 16 → 32 channels),
and `test_regression.py::test_float32_identity_keeps_low_bits` (x = 1 + k·2^-20 through a 3x3 identity: bits below
19 bits must survive).

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **The matrix unit cannot do it.** Its source registers hold 19 bits and its accumulation is ~2^-9 relative even
  for exact bfloat16 inputs (measured for aten_mm on this Blackhole): float32 operands straight through miss by ~2^9
  (Phase 0 probe: 2.8e-4 – 1.25e-3 T), and splitting float32 into bfloat16 pieces (bf16x3) through it still misses (aten_mm
  measured ~2e-2). torch-tt computes float32 conv on the vector unit. A working precedent is aten_mm's
  `fp32_sfpu_rank1` regime: rank-1 updates on the SFPU with the float32 accumulators resident in DEST for the whole K,
  B tiles staged into DEST with `UnpackToDestFp32`, A elements read from L1 by the math RISC, no float32 data through
  SrcA/SrcB. Any method that meets the bound is fine.
- **The bfloat16 path stays on the matrix unit** and must not slow down (CT-selected regime per dtype).
- Float32 weights are prepared on the device like bfloat16 ones (Refinement 1); the gather / window path carries
  4-byte elements already (`e_act`).
- Build it at Phase 0's bar (fill the grid). Report float32 vs bfloat16 device time on unet_l0_3x3 and vae_512_128
  (measured by hand, not golden cells) in changelog.md.

**Done when**: the 5 cells pass; every bfloat16 cell stays green with unchanged device time (± noise); `verify_supported`
reports no loud category.
**Outcome**: float32 in SUPPORTED; the 5 items pass (targeted golden slice 10 / 10 with bfloat16 representatives,
precision matrix 84 / 84 over 14 facet shapes, unit dir 122 / 122). The exact-float32 path the goal asked for was built
first: the K-block matmul on the SFPU (rank-1 updates, A splatted from the window by the math RISC, weights unpacked to
DEST, C in DEST; every other stage UnpackToDestFp32): ≤ 2^-21.84 T everywhere, identity bit-exact. Mid-refinement the
user's accuracy bar (Definition, 2026-12-04) moved float32 to the pipeline defaults with "fp32 accumulation on the
matrix unit is fine, no vector-unit path", so the default is the matrix unit again (relative RMS 1.1e-3 – 1.5e-3;
device unet_l0_3x3 4.06 ms / vae_512_128 3.39 ms vs bfloat16 1.12 / 1.57) and the SFPU path is the opt-in
`TT_CONV2D_FP32_SFPU=1` (38.5 / 40.8 ms after five measured levers, bound by the math RISC's instruction issue: two
dynamic SFPLOADI words per splat). bfloat16 device time unchanged (unet_conv_in 351.7, unet_l0 1117.6, vae_512_128
1572.3 µs). Plan fallbacks (one-row window, lean L1 profile; only where nothing fit) also fixed Refinement 3's bfloat16
finding (1,1280,16,16) 3x3 stride 2. Remaining: float32 at C_in ≈ 2560 with a 3x3 kernel has no L1-fitting window in
either mode and is a SupportRefusal (lever: channel-chunked windows); no golden cell.

### [x] Refinement 5 — Speed up the remaining SDXL shapes

**Type**: perf

**Goal**: the rest of the SDXL UNet and VAE shapes through the ATen entry, bfloat16. Targets (device time per call):
no slower than the best of the core's two NHWC times at Phase 0 (the NCHW conversion hidden behind compute), and closer
to the roofline where that is far from it: FPU utilization ≥ 0.6 at HiFi4 on the compute-bound cases, a few times the
DRAM floor on the data-movement-bound ones.

| Golden case | Phase 0 core best (µs) | Target (µs) |
|---|---|---|
| unet_l0_3x3 (PERF FOCUS 3) | 625 | ≤ 620 (util ≥ 0.6) |
| unet_l1_3x3 (PERF FOCUS 4) | 796 | ≤ 660 (util ≥ 0.6) |
| unet_down0_s2 | 305 | ≤ 250 |
| unet_shortcut_1x1 | 78 | ≤ 78 |
| unet_up1_cat960_3x3 | 1292 | ≤ 1000 |
| unet_up2_cat640_3x3 | 1258 | ≤ 1250 |
| unet_conv_in | 134 | ≤ 134 (output write floor ~50) |
| unet_conv_out | 460 | ≤ 200 (input read floor ~50; N = 4 pads to a 32-wide tile) |
| vae_512_128 | 750 | ≤ 750 |
| vae_512_256 | 3325 | ≤ 3300 |
| vae_256_512 | 3039 | ≤ 3040 |
| vae_128_1024 | 2705 | ≤ 2700 (in + out 536 MB: DRAM floor ~1.2 ms) |
| vae_conv_out | 1711 | ≤ 1200 (268 MB in: read floor ~0.6 ms; N = 3 pads to 32) |

**Verifier notes**:
- Start from the measured breakdown of the ATen path (/perf-measure ablation): where the NCHW conversion, the gather,
  the matmul and the writes stand on each case. Two regimes: compute-bound (C ≥ 320, 3x3: L0, L1, the concat inputs,
  the VAE 3x3s) and data-movement-bound (conv_in's 21 MB of output, conv_out's and the VAE conv_out's input reads, the
  1x1s, the stride-2 conv). The Phase 0 table shows the core's TILE I/O at 2x its ROW_MAJOR time on vae_128_1024 and
  vae_conv_out: large-HW, small-C cases are where the tile conversion costs.
- Levers in `ttnn/ttnn/operations/examples/master.md` matching each regime. Precision: the bar under Definition
  (pipeline defaults); HiFi2 with fp32 accumulation is acceptable wherever the golden suite still passes.
- One trailing perf tournament follows this queue; it starts from the `attention: PERF FOCUS` cases in feature_spec.py
  (in order: unet_l2_3x3, unet_up0_cat2560_3x3, unet_l0_3x3, unet_l1_3x3).

**Done when**: measured device time improves on the cases above, meeting the targets or recording SOL / measured / gap
per case in changelog.md with the bound classified; the golden suite stays green; Refinement 2's cases do not regress.
**Outcome**: device µs (profiler, chip 2, before = the Refinement 4 commit re-measured) unet_conv_in 357.7 → 245.1,
unet_conv_out 604.1 → 357.2, unet_l0 1116.4 → 800.4, unet_down0_s2 666.7 → 438.7, unet_l1 1369.5 → 915.1,
unet_shortcut_1x1 240.7 → 178.3, cat960 2194.9 → 1517.8, cat640 2606.5 → 1860.4, vae_512_128 1571.8 → 1031.4,
vae_512_256 5453.5 → 3509.0, vae_256_512 5953.9 → 3751.7, vae_128_1024 10318.5 → 6768.8, vae_conv_out 6680.0 →
4169.3; Refinement 2's cases all faster (unet_l2 565.8, cat1920 780.5, cat2560 1720.8, up0_shortcut 378.4). No target
met (26–38 % faster each; per-case SOL / gap / bound in changelog.md). Levers: bfloat16 at HiFi2; pixel-granular
window-fill columns (face-row halo reads); the NCHW conversion reorganized in compute (no RISC gather); a dynamic
conversion-unit dispenser; n-grouped multicast for one-row whole-N plans. Bound now: the conversion phases are
DRAM-bound (~300 GB/s) and serialized with the core (A + C ≈ 17–70 % of the call); the core is multicast-lockstep /
compute bound on the UNet 3×3s and window-fill bound on the N = 1-tile convs. Next: remove the xs / ys DRAM round trips
(the core reading NCHW with tall channel-chunked windows; the output transposed in the core's epilogue), not done here —
each is a new dataflow for the core's fill / epilogue, beyond this refinement's scope; the perf tournament starts from
the breakdown in changelog.md.

### [x] Refinement 6 — Wrong values on small planes with wide channels (found after the run, by the by-hand sweep)

**Type**: correctness

**Goal**: bfloat16 calls on small planes (13x13, 14x14, 7x7: a few tile rows of pixels per image) with 256 to 640
channels return wrong values. ResNet's and VGG's last stages are such calls. The lead's by-hand sweep after the run
(`tests/sweeps/test_aten_conv2d_sweep.py`, 202 cases) had 196 passed, 4 refused (float32 with C_in 1920 / 2560, the L1
budget) and 2 failed: (1, 512, 14, 14) x (512, 512, 3, 3), padding 1, randn with bias and opinfo without. A probe
around them, on the run's HEAD (op directory at 97aa256779b):
- fails: 14x14 with C 256 / 384 / 512 / 640 (3x3 padding 1, and without padding), 13x13 and 7x7 with C 512, batch 2
  at 14x14, the 1x1 conv on 14x14 with C 512, C_in 512 to C_out 256 and C_in 256 to C_out 512;
- passes: 16x16 and 28x28 with C 512, 14x14 with C 1024, 56x56 with C 64, float32 on the same shapes, every SDXL
  shape;
- with x's tile padding zero (ttnn.from_torch) the same calls still give PCC 0.13 to 0.97, different from one run to
  the next on identical calls (a race between cores, or partials read before they are written); with it poisoned
  (the suite's chokepoint) values up to 3e38;
- history (the op directory checked out at earlier commits, the same probe): at Refinement 4's commit 14x14 C 512
  (3x3 and 1x1) already gave wrong values (PCC 0.991, error up to 212 with zero padding; 1008 non-finite outputs with
  poisoned padding, so x's tile padding reached the result); from Refinement 5's commit on, non-finite values even with
  zero padding. Refinement 5's levers (half-tile edge reads and pixel-granular columns in the TILE window fill, the
  NCHW conversion in compute with the dynamic dispenser, n-grouped multicast for one-row whole-N plans) are the first
  suspects for the garbage; the padding read is older.
Find which plan these calls take and why it is wrong, fix it (or route these calls to a plan that is right), and make
sure no plan reads x's tile padding into a result.

**Golden cells added** (`feature_spec.py`, bfloat16): `small_plane_512_14x14`, `small_plane_256_14x14` (no bias),
`small_plane_1x1_14x14`, `small_plane_7x7_b2`, `small_plane_384_13x13` (opinfo values, no bias),
`small_plane_s2_to_14x14` (stride 2 from 28x28: the output plane is 14x14; not probed, ResNet's downsampling conv).

**Done when**:
- The six cells pass with x's tile padding poisoned, three runs in a row each (the failure changed between identical
  calls), and the whole golden suite stays green.
- The by-hand sweep passes (copy it from the lead's `/localdev/jmitrovic/sweeps/test_aten_conv2d_sweep.py` if it is
  not under `tests/sweeps/`); refusals only where L1 cannot hold the call (say which).
- No perf regression above 3 % on the SDXL perf cells.
**Outcome**: the plan was the partial-grid whole-N weight multicast (4-7 cores, one phase-B unit each), so every core
converted 2-3 phase-A units. Compute's batched transpose (`nchw_transpose_stream`) read `cb_phase_g` tiles d = 0..3
linearly from the CB pointer, and `transpose_tile` / `pack_tile` never wrap. With 14 / 13 / 7 rows per unit a core's
second unit started mid-ring, so its batches read past the CB: xs rows 2, 3, 10, 11 were stale L1 (NaN or 3e38 when that
L1 held them). Fixed by cutting each batch at the nearer ring end. xs is now bit-exact; the six cells pass 3x each with
NaN padding; the sweep has 198 passed, 4 refused (float32 3x3 with C_in 2560 / 1920: no window fits L1) and 0 failed;
the 17 SDXL perf cells are within ±1.6 %. Not done here (a cost-model change): these cells run 1.8-4.1x faster on the
88-core n-grouped plan the solve picks with `WEIGHT_MCAST_PARTIAL_GRID = 0` (512_14x14 195 → 70 µs). Lever: partial-grid
plans also price the n-grouped candidates (changelog "Refinement 6").

### [x] Refinement 7 — Dilated convolutions whose window does not fit L1 (Panoptic-DeepLab's ASPP and res5)

**Type**: capability + perf

**Before this refinement** (lead, from the torch-tt PoC; keep both): the writer's `cb_phase_out` pops are cut at the
ring's end (the watcher's `cb_pop_front` assert on 23 of 41 SDXL / Qwen3.8 convs), and the NCHW <-> NHWC conversion
units of phases A and C are split statically (core i takes i, i + cores, ...) instead of by Refinement 5's dynamic
dispenser. The dispenser read a stale index from the atomic return slot now and then on Blackhole: one unit ran twice
and another never, so whole models (SDXL's VAE, ResNet-50) were nondeterministic. It stays behind `CONV_TAKE_DYNAMIC`
(debug). Device time with the static units: -0.4 % weighted over the SDXL convs.

**Goal**: Panoptic-DeepLab (Detectron2's R52-DC5, Cityscapes, 512x1024 input; tt-metal's
`models/experimental/panoptic_deeplab`) has 7 dilated 3x3 convolutions that aten_conv2d refuses with `SupportRefusal`
("no window block extents fit the L1 budget"):
- the ASPP branches of both heads: (1, 2048, 32, 64) x (256, 2048, 3, 3), dilation 6 / 12 / 18, padding = dilation;
- res5's last block: (1, 512, 32, 64) x (512, 512, 3, 3), dilation 8.

The window regime holds (block_h + 2d) rows x (block_w + 2d) columns x all C_in channels, which at these dilations
does not fit L1 even for the smallest block. torch-tt then runs its composite (im2col by window slices plus one matmul
per tap), 1.7-5.6x slower than aten_conv2d on the same shapes undilated (traced replay, bh-lb-18):

| conv                  | path        | time           |
|-----------------------|-------------|----------------|
| ASPP, dilation 1      | aten_conv2d | 1.91 ms        |
| ASPP, dilation 6 / 12 | composite   | 3.13 / 3.27 ms |
| res5, dilation 4      | aten_conv2d | 0.24 ms        |
| res5, dilation 8      | composite   | 1.34 ms        |

Together about 20 of the model's 44 ms per image. Make these calls run in aten_conv2d, at about the speed of the same
conv undilated. Levers:
- a window that holds only the rows and columns the taps read (rows h, h + d, h + 2d and three column runs per block,
  instead of 2d + 1 contiguous rows and columns);
- channel-chunked windows (K order (chunk, tap), op_design.md's own note), so a window holds a slice of C_in.

Every plan that solves today stays unchanged.

**Golden cells added** (`feature_spec.py`, bfloat16): `pdl_aspp_d6`, `pdl_aspp_d12` (perf), `pdl_aspp_d18`,
`pdl_res5_d8` (perf, no bias), `pdl_res5_d4` (runs today: regression), `pdl_aspp_d1` (runs today: the perf reference).

**Done when**:
- The new cells pass, with no refusal, and the whole golden suite stays green.
- The by-hand sweep (`tests/sweeps/test_aten_conv2d_sweep.py`) has refusals only where L1 cannot hold the call (say
  which).
- Device kernel time: `pdl_aspp_d12` within 1.3x of `pdl_aspp_d1`, and `pdl_res5_d8` within 1.5x of `pdl_res5_d4`.
- No perf regression above 3 % on the SDXL perf cells.
- Determinism: each new cell is bit-identical over 10 calls in a row, with the output's DRAM filled with a different
  junk value before each call.
**Outcome**: both levers built as fallback-only window modes (`_solve_dilated_fallback`, tried when the dense solve
returns nothing, so every plan that solved before is unchanged): sparse window rows (`win_d_h`, the k_h row runs the taps
read) and sparse rows + channel-chunked windows, K order (chunk, tap). Device µs (chip 0): pdl_aspp_d6 / d12 / d18
refused → 269 / 297 / 307 (d12 = 0.09x pdl_aspp_d1's 3173), pdl_res5_d8 refused → 122 (0.68x pdl_res5_d4's 180); the six
pdl cells pass, 10-call bit-identical over junk-filled DRAM; the sweep has 202 passed / 0 refused (its four float32
refusals now run chunk-major); SDXL perf cells within noise (vae_conv_out median +1.0 %). Bound now: the ASPP cells run
one unit per core at bm 2 / bn 3-4 / bk 36, 17 K-blocks; the chunk choice is a modelled near-tie with a ±10 % measured
spread (d18 prefers 8-tile chunks). Next: the undilated references themselves run 10.3x (aspp_d1, chunk-major: 309 µs)
and 1.47x (res5_d4, sparse rows: 123 µs) faster when forced onto the new modes — pricing those candidates in the regular
solve is the next lever; not done here because this refinement keeps solved plans unchanged (changelog "Refinement 7").
