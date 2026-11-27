# Verification Report: indexer_fused

## Code Review

Fixed:

1. **Golden suite failed 61 cells under the eval's L1 capture** (`L1ProfilingError: peak_total=2^64 − n`). Cause: the
   persistent exchange resources (L1 scratch, port mailbox, arrival/ready semaphores) were keyed by the call shape and
   link count, and a call with a new key freed the previous set inside the next test's capture window (negative peak).
   The implementer's runs used `run_safe_pytest.sh`, which does not capture L1, so the failure never showed. Fix:
   - `MeshResources` (per mesh, created once, never freed by a call): the 4 arrival semaphores on the whole A region,
     the ready semaphore and the port mailboxes on the whole port row, sized from the grid only.
   - `Exchange` (per call): the send/landing scratch is an op intermediate allocated by each call (one mesh allocation:
     the same address on every chip). The ready fence already keeps every neighbour write inside the call's program;
     on a program-cache hit, `apply_descriptor_runtime_args` re-points the scratch-backed CBs (`UpdateDynamicCircularBufferAddress`)
     and the runtime args carry the new landing addresses.
   Result: 0 failures from the op; trace replay and determinism (`test_regression.py`) green.
2. **Program hash was missing compile-time inputs**: the cache's shape and ND-shard memory config (they feed the
   cache `TensorAccessorArgs`), qr / weights_proj / k_norm dtypes (CB formats), and the position page size. Added.
3. **DRY: L1 budget restated every CB size by hand** in `Plan` and had already drifted (bf8 hard-coded for wk, a
   removed CB still counted). The Q and A CB sizes now live once in `_q_cbs` / `_a_cbs`; the budget check and the
   program descriptor both read them. `Plan` takes the call's dtypes (part of the plan key).
4. **L1: `cb_k_sq` removed.** Its lifetime was disjoint from `cb_k_sum`'s (the sum is popped by the centering);
   `cb_k_sum` now also carries (x−mean)² and ·rstd. The variance reduce reads it per tile (`WaitAndPopPerTile`), so FIFO
   wrap is safe. −16 KiB·R per A cell.
5. **Latent wrap bug in `cb_ln_stat`**: mean, var and rstd are three FIFO pushes into a CB of `R` pages, and the rstd
   read is indexed (Col broadcast, `WaitUpfront`). For R ≥ 4 with 0 < R − R_fin_k < R/2 the rstd window straddles the
   CB end (no INPUTS shape reaches R ≥ 4 today; S > 2592 does). Capacity is now `3·R`.
6. **q precision under bf16 DEST**: q carried a +1.5% median magnitude bias (got/true median 1.015, rel-RMS 0.0196 vs
   0.0083 with fp32 DEST; PCC 0.99990, so not a scale bug — bf16 K-block accumulation). The prompt allows fp32
   accumulation where it costs no measurable perf. Q compute now always runs fp32 DEST with a Float32 interm
   (`Q_FP32_ACCUMULATE`). Perf-flagged case: 44.57 → 44.65 µs (verdict: within noise).
7. **Drift: `weight_dtype=bfloat16` worked but was not declared.** CB formats already follow `wk.dtype` / `wq_b.dtype`.
   All 56 bf16-weight NoPE cells pass, so `bfloat16` was added to `SUPPORTED["weight_dtype"]`.
8. Removed `test_indexer_fused_debug.py` (print-only debug probe, no assertions); its record is in git history.

Not changed (noted):
- `D/32 = 4` (key tiles per row) is a literal in the kernels. It is the op's fixed head dim (contract), not a block
  knob.
- The A writer waits on `cb_k_cache` per fin row (4 tiles) while compute pushes the whole fin block. R_fin_k ≤ 3 on
  every INPUTS shape and the write barrier is once per call, so there is no per-unit completion boundary to fix.

## Prompt Rules (`eval/prompts/indexer_fused.txt`)

| Rule | Status |
|------|--------|
| ONE fused native implementation, one `generic_op` per call, no ttnn op / CCL / composite calls | holds: one `ttnn.generic_op` on a `MeshProgramDescriptor`; host side only allocates outputs + the per-call scratch |
| Positions read on device in every kernel that needs them; never on host / CT / hash | holds: A reader, A writer, port reader read `kv` (writer also slot, valid) with `invalidate_l1_cache()`; compute gets `o_t` through `cb_meta`; trace replay test green |
| Cache: exactly the stripe's rows of `[kv, ceil32(valid))`, everything else bit-identical | holds (every golden cell checks every element after every chunk) |
| Every partial included once; cross-device adds in fp32; LayerNorm on the complete sum | holds: fp32 partial via unpack-to-dest fp32 + SFPU add of bf16 arrivals; FIN rows normalize the full sum |
| compute_kernel_config is a floor | holds: A always fp32 DEST, Q fp32 DEST (above the floor) |
| `num_links` respected | holds: A cell c → link c % L, 2·L ports |
| Transport cores carved out of the grid | holds: port row 0 |
| Repeated calls: no host sync, persistent semaphores, deterministic | holds after fix 1 (a single `synchronize_device` when a mesh's resources are first created, outside any trace) |
| Ring uses both directions | holds (`role_of`, n_fwd / n_bwd split by row parity) |
| Topology enum import | holds |

No soft-guidance advisories outstanding.

## Registry Conformance
- `INPUT_TAGGERS = {}`, `SUPPORTED` (8 axes), `EXCLUSIONS = []`, `validate()` (SUPPORTED per axis, then EXCLUSIONS,
  raising `UnsupportedAxisValue` / `ExcludedCell`; caller errors raise `ValueError`) present and wired. `indexer_fused()`
  calls `validate()` first. The op file declares no `INVALID`.
- Auto-fix from evidence: `weight_dtype` += `bfloat16` (fix 7).
- INVALID audit (`feature_spec.py`): `INVALID = []`. Correct: TARGET has one layout (TILE) and one activation dtype
  (bf16), so the canonical bf8+ROW_MAJOR entry does not apply; no cross-tensor couplings; no weight-less
  canonicalization cells (the norm affine is mandatory). Mesh-geometry feasibility is pruned at collection
  (`cell_feasible`), not INVALID.

## Design Conformance
- Algorithm and topology: R0 as designed (Q stream by columns with qr multicast; A by row bands with [wk|wp]
  multicast; rows-scattered relay chains with runtime destinations; key LayerNorm on the stripe owner; in-place cache
  write).
- Work distribution fills the grid as designed: 64 Q cores + 20–27 A cells + injectors + ports; core sets are merged
  rectangles; not dispatch-bound (max gap 0.49 µs).
- Blocking knobs are host constants with one source each (`Q_GRID`, `KB_Q_MAX`, `KB_A_MAX`, `DEPTH_Q`, `DEPTH_A`,
  `DEPTH_PORT`, `Q_FP32_ACCUMULATE`); CB sizes, trip counts and CT args derive from `Plan`. Departures from the design's
  Phase 0 values (`kb_a` 4 → 14, `DEPTH_PORT` 2 → 8) were measured by the implementer (55.1 → 44.6 µs).
- Expression: Q reader one barrier per K-block, Q writer one barrier per call, A reader one barrier per K-block, the
  port batches pulls and sends. No per-unit handshakes on a planned extent > 1.
- Performance-conformance gap: the design estimated ≈ 24–25 µs; measured 44.7 µs. The cause is the injector DRAM
  starvation the design listed as a lamp, not a structural deviation. Filed as Refinement 2.

## L1 Ledger Audit
- Currency: `l1_ledger.md` rewritten to match the code. Removed `cb_qr_stage`/`cb_wkwp_stage` (the injectors declare the
  receivers' CBs) and `cb_k_sq`. Added `cb_k_sum`, `cb_k_cent`, `cb_port_desc`, the per-call exchange scratch and the
  per-mesh resources. Updated `DEPTH_PORT = 8`, `kb_a ≤ 14`, `cb_ln_stat = 3R` and Q interm Float32.
- Capacity vs live set: `cb_k_sq` (disjoint from `cb_k_sum`, no justification) removed in place. `cb_ln_stat` grew to
  3R for correctness (wrap). No over-sized CB remains. No collapsed extent: every R-scaled CB spans `a_row`, and the
  streaming windows (`cb_wk_block`, `cb_wp_block`, `cb_qr_block`, `cb_wqb_block`) are `DEPTH × block`.
- Page format vs DEST: A side fp32 DEST with Float32 working CBs. `cb_kw_send`/landings are bf16 under fp32 DEST by
  contract ("partials MAY travel in bfloat16"); every add is fp32 in DEST. Q interm Float32 with fp32 DEST. No 32-bit
  page under 16-bit DEST.
- Disjoint lifetimes: `cb_k_sum`/`cb_k_sq` merged; remaining pairs are concurrent or have recorded reasons.
- Bounds: `R·Kt_a` (resident band) and `Rb·kb_q` are bounded by the host budget check (ValueError rather than a
  streaming fallback). The band fits up to R ≈ 9 at Kt_a = 56 (S ≈ 7700 for Kimi), beyond every INPUTS shape.
- Block-size defaults: interleaved spread over the grid (Q 64 cores, A one row band per cell), coarsest block that fits
  (`kb_a` 14, `kb_q` 8, clamped by the budget).
- Per-core footprint: Q `2·Rb·kb_q·2048 + 2·kb_q·C·w + Rb·C·5184` (Kimi 245 KiB, S=2560 876 KiB);
  A `R·Kt_a·2048 + 2·kb_a·(4w + Hw·2048) + R·(15 + Hw)·4096 + …` (Kimi 375 KiB + 30 KiB scratch; S=2560 740 + 90 KiB);
  port ≈ 64 KiB.
- Data-movement budget: unchanged and consistent with the code (each tensor crosses DRAM once; hidden band re-pushed
  without a second read; γ/β read per fin-k core, counted). Cheapest-traffic split R0 is implemented.

## Precision Baseline

`tests/ttnn/unit_tests/operations/indexer_fused/test_indexer_fused_precision_baseline.py`: system mesh 2×2, Linear,
sp_axis 0, three-chunk schedule, all devices pooled per output. Gated on PCC and relative RMS (`helpers.TOLERANCES`).
With `Q_FP32_ACCUMULATE` the results are independent of `fp32_dest_acc_en` and of weight dtype to the shown precision.

| Shape | Output | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP p99 (bf16) | got/true median (p95−p5) |
|-------|--------|-----|-------------|--------------|------------------|----------------|--------------------------|
| Kimi S=128 | q | 0.999965 | 0.047 | 0.0067 | 0.0083 | 153 | 1.0001 (0.096) |
| | weights | 0.999994 | 0.023 | 0.0035 | 0.0045 | 40 | 0.9972 (0.037) |
| | cache | 0.999951 | 0.066 | 0.0080 | 0.0100 | 178 | 0.9996 (0.100) |
| Kimi S=640 | q | 0.999965 | 0.051 | 0.0067 | 0.0083 | 150 | 1.0001 (0.096) |
| | weights | 0.999994 | 0.037 | 0.0035 | 0.0045 | 37 | 0.9972 (0.038) |
| | cache | 0.999951 | 0.079 | 0.0081 | 0.0101 | 175 | 0.9994 (0.101) |
| DeepSeek dims S=640 (H 64) | q | 0.999965 | 0.050 | 0.0067 | 0.0083 | 150 | 1.0001 (0.096) |
| | weights | 0.999994 | 0.032 | 0.0035 | 0.0046 | 37 | 0.9972 (0.038) |
| | cache | 0.999951 | 0.079 | 0.0081 | 0.0101 | 175 | 0.9994 (0.101) |
| Kimi S=2560 | q | 0.999965 | 0.052 | 0.0067 | 0.0083 | 148 | 1.0001 (0.096) |
| | weights | 0.999994 | 0.030 | 0.0035 | 0.0045 | 36 | 0.9972 (0.038) |
| | cache | 0.999951 | 0.100 | 0.0081 | 0.0101 | 178 | 0.9994 (0.101) |

Before fix 6 (bf16 DEST, Kimi S=640): q PCC 0.99990, rel-RMS 0.0196, got/true median 1.015.

**Assessment**: every output is bounded by its output format (bf8 q / cache, bf16 weights). The got/true spreads are
broad and centered within 0.3% of 1.0, so there is no scale bug. The weights' −0.3% median is constant across shapes,
within tolerance, and comes from the bf16 exchange of partials (the contract allows it). q at bf16 DEST is now 2.4×
better than the 1.5× unfused-chain bound requires.
**Recommended tolerances**: the defaults in `helpers.TOLERANCES` hold.

## Verifier CLI Summary (`verifier_report.json`, final run)
- supported_pass: 137
- xfail_expected: 122 (all `variant=rope_hadamard` → Refinement 1)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1 — `test_regression.py::test_trace_replay` failed only in the graded run. `eval/l1_profiling.py`
  requires a `device`/`mesh_device` funcarg, and this test uses the suite's `trace_mesh_device` fixture. It passes
  under `run_safe_pytest.sh` (17/17). Golden-suite / harness issue, not op behavior. Report it to the suite owners.

## Performance (perf-flagged case, `perf_measure.py`, 5 experiments)

Fastest chip 44.67 µs, slowest 47.66 µs, spread 2.99 µs, not dispatch-bound (target 27.5, roofline 20.6 µs).
Per-chip zone breakdown (profiler run, µs from program start):

| Part | Kind | Measured |
|------|------|----------|
| qr injector (0.49 MB, single DRAM reader) | local | 2.4 → 37–42; Q matmul ends 39–45, q write ends 40–47 |
| [wk\|wp] injector (0.36 MB, single DRAM reader) | local | wk 2.3 → 23–25, wp → 31.5–34; A matmuls end 33–35 |
| ready fence | TRANSPORT | ends 3.2–6.3 (hidden behind the matmuls) |
| chain + LayerNorm + weights after the A matmuls | OVERLAP | +10–14 (A writer ends 44.8–49.7) |

Queue order follows this breakdown. The local streams dominate with large headroom against the DRAM roofline, so the
local fix comes first (Refinement 2, both injectors). The OVERLAP tail follows (Refinement 3); it only shows once the Q
stream stops ending at the same time. Then a Q knob co-tune (Refinement 4). **TRANSPORT**: no refinement. Per entry
the payload is ≤ 12 KiB and ≈ 0.15 MB per chip; `fabric_ring_exchange` measured relay as the fastest transport, with a
~5 µs fixed exchange cost that a second link does not reduce. The ready fence here is already paid during the matmuls.

## Recommendations
- Next candidate after Refinement 4, only if zones then show the A chain critical: the design's deferred A regimes
  (R3 `a_2d` 59 cores 11.0 µs vs the 20-core layout's 15.3 µs in the op model; R4 `a_ksplit`). Both are scheme-changes.
- The resident hidden band has no streaming fallback: S beyond ~7700 rows (Kimi) raises ValueError at plan time. No
  INPUTS shape is near it.
- `matmul_block` with `LastBlockTarget::Interm` + packer L1 accumulation leaves the packer in L1-accumulate mode (the
  kernel resets it with `pack_reconfig_l1_acc(0)`). The implementer filed this helper friction in its breadcrumbs.
