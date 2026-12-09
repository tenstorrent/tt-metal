# Verification Report: matmul_reduce_scatter

Box: 8 × Blackhole p150b (LoudBox, system mesh 2×4, **no wrap links**). Golden results: `/tmp/mrs_golden4`
(`verifier_report.json` copied to `perf/verifier/verifier_report.json`). Perf: `perf/verifier/breakdown.md`.

## Code Review

Fixed (every item is in the code):

1. **Scale bug in the fp32 K-block spill (correctness).** With more than one K-block the matmul helper spills the fp32
   partial to `cb_partial_spill` and reloads it with `copy_tile`. Through SrcA the reload is truncated to TF32 on
   every K-block: a systematic shrink of ~2e-4 per K-block. On 2560×8448×7168 (33–264 K-blocks) the got/true median
   was 0.986 (kb = 4) / 0.953 (kb = 1), rel-RMS 0.054 at PCC 0.9996 — the high-PCC / high-RMS scale signature, not
   rounding. 4 golden cells failed it as `numerical-precision`. Fix: tag `cb_partial_spill`
   `UnpackToDestMode.UnpackToDestFp32` when `nkb > 1` (`compute_cfg.unpack_to_dest_mode`), so the reload is
   lossless. After: rel-RMS 0.0049, median ratio 1.0000, on the same shape.
2. **Spill CB overrun (correctness, silent L1 corruption).** Found with `--dev` LLK asserts:
   `LLK_ASSERT(remaining >= num_words, "CB push_back: fifo_wr_ptr would exceed fifo_limit")` on CB 2. The spill CB held
   `P = nom_m·nom_n` pages, but the helper pushes one *subblock* per push; on a core whose extent is below nominal (a
   2×2 core → one 4-tile subblock in a 6-page CB) the second push straddled the FIFO end and wrote 8 KB past the CB.
   Non-dev runs passed by luck. Fix: `Plan.spill_pages` = `P` rounded up to a multiple of the lcm of every subblock
   size any core packs (new host twin `_subblock` of `mrs::choose_subblock`; the header already claimed it existed),
   plus a credit-only realignment of the (empty) spill FIFO to its base before every piece in the compute kernel.
   Both forced (32 K-blocks) and natural (8 / 22 K-blocks) spill cases now pass under `--dev`.
3. **Scratch lifetime (graded-suite failure + trace hazard).** The implementer cached one slot scratch per mesh and
   *deallocated and re-allocated* it inside a call when a plan needed a different size. Graph capture saw a free of a
   buffer allocated before the call → `peak_total` underflow; **330 golden cells** failed with `L1ProfilingError`.
   It is also a trace hazard (alternating call sites free each other's slots and mailboxes). Now the slot scratch
   (`cb_finished` + `cb_landing_*`) is a per-call intermediate (`_slots`), and the port mailboxes are a persistent
   per-(mesh, grid, L) buffer (`_mailbox`, never replaced: its size does not depend on the plan). `_l1_top` and its
   special-casing are gone; budget = lowest occupied L1 − base − 64 KiB.
4. **Output allocated before the plan** so an L1 `memory_config` output is already below the plan's L1 budget (the
   design's "− output-in-L1 bytes"; previously the output was allocated after the budget was taken).
5. **DRY: `MBOX_STRIDE`** was a host constant and a second literal `16` in the port reader. Now a compile-time arg
   of the port reader from the host constant.
6. **Port core set** was one `CoreRange` per port cell; merged (`CoreRangeSet.merge`) into strip rectangles
   (DISPATCH-BOUND rule).
7. **Duplicate caller check**: the entry called `_check_caller` twice (once in `validate`, once with
   `memory_config`). `validate()` now takes `memory_config=None` and runs the check once.
8. **Deprecated APIs**: `noc_async_read_tile` / `noc_async_write_tile` → `noc_async_read_page` /
   `noc_async_write_page` (reader, writer).
9. **Stage ablation instrumentation** (perf breakdown only): `TT_MRS_ABLATE=no_xfer,no_math,no_read` (host
   `_ablations()`, kernels `mrs::ablate`, part of the program hash). Off by default; results are wrong under it, so
   it is measured with `CCL_PERF_QUICK=1` only.
10. **Acceptance directory** runs as a whole again: the new precision-baseline file holds a module-scoped mesh, and
    the directory conftest orders it before the immutable acceptance file (whose session-scoped mesh stays open).

Deferred to refinements (architectural): the operand DRAM→multicast schedule, the port transport pipeline and the
matmul subblock / spare-cell knobs (perf refinements 2–4 in `op_requirements.md`).

## Registry Conformance

- `INPUT_TAGGERS` (`alignment`, signature `(inputs, axes)`), `SUPPORTED` (every gated axis incl. `alignment`,
  `num_links`, `topology`), `EXCLUSIONS = []`, `validate()` (caller `ValueError`s, then SUPPORTED per axis, then
  EXCLUSIONS, via `UnsupportedAxisValue` / `ExcludedCell`) are present and wired; `validate()` is the first call of
  the entry point. The op file declares no `INVALID`.
- No SUPPORTED auto-fix was needed (`xpass_drift = 0`).
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. Correct: TARGET has no ROW_MAJOR (the bf8b+RM canonical
  entry does not apply), no weight-less canonicalization exists, and the infeasible (topology, axis) / scatter-split
  cells are pruned by device capability (`topology_feasible`, `scatter_feasible`), not declared. No cross-tensor
  entries.
- **Prompt rules** (`eval/prompts/matmul_reduce_scatter.txt`), all MUST rules hold: one `ttnn.generic_op` with its
  own kernels; a piece is sent as soon as it is finished, no partial in DRAM, Line order farthest owner first / own
  block last; every cross-device add in fp32 DEST; `compute_kernel_config` honoured as a floor (fidelity as given,
  fp32 DEST always); one port per (link, direction), `num_links` validated (ValueError), never clamped; Ring uses
  both directions. The soft rule "measure the port / compute split" is open: the 10 − 2L spare strip cells are idle
  (perf refinement 4).

## Design Conformance

- Algorithm, pipeline topology, the 2D multicast per half, the bidirectional ring / line schedules, in-DEST
  finish, per-piece sends: as designed.
- Work distribution fills the grid: a 10×10 matmul rectangle (two 50-core halves) plus 2·L port cells. Both
  dataflow halves are batched (one DRAM barrier per window, one write barrier per stored piece, multi-packet batches
  on the ports).
- Blocking knobs are parameters with one source (`make_plan`): C, kb, orientation, residency modes, D_STREAM /
  D_FIN / D_STAGE, pkt_tiles, L, SB_LIMIT, MBOX_STRIDE (now). The kernels read them as CT args. No CB scales with an
  op dimension unconditionally: resident slabs are predicate-guarded by `fits_l1` with a STREAM fallback.
- Recorded deviations (implementer, accepted): both operand families on the reader (the writer is a non-blocking
  polling loop whose landings other chips wait on); no landing credits (`D_land` = all arrivals; a plan that does not
  fit raises ValueError); a DRAM read barrier per window, not every `batch` tiles — the last one is the main operand-
  movement perf lever (refinement 2), not a conformance break, because the window is the planned block.

## L1 Ledger Audit

- **Currency**: fixed. `cb_partial_spill` capacity is `spill_pages` (was `P_fin`, which overran — Code Review 2).
  `cb_landing_bwd` in Ring aliases `cb_landing_fwd`'s region (was described as "1 page"). The scratch-lifetime
  deviation is rewritten for the per-call slots / persistent mailbox. All other rows match the descriptor.
- **Capacity vs live set**: `cb_landing_*` spans the group × chunk axes (every arrival of the call) by design (no
  credits); its bound is checked by `fits_l1` and recorded. `cb_partial_spill`'s capacity may exceed the live set by
  < one lcm step; justified by the push-granularity rule. No other over/under finding.
- **Page format vs DEST**: DEST is fp32. `cb_partial_spill` is Float32 (correct). `cb_finished` / landing are bf16
  under fp32 DEST: the output ABI and the wire format are bf16 by spec ("partials MAY travel in bf16"), so justified.
- **Disjoint lifetimes**: every pair has a reason in the ledger.
- **Bounds**: `D_land ≤ (G−1)·C` (Ring) / `2(G−1)·C` (Line), clamped by `fits_l1` (else ValueError); kb a divisor of
  Kt; `spill_pages ≤ P_fin + lcm − 1 ≤ P_fin + 11`.
- **Data-movement budget**: present and consistent. The one surplus — A read 2× when the halves cut columns (the
  perf-focus case: +2.6 MB) — is recorded as a lamp without a positive reason. It is **folded into refinement 2**
  (operand data movement), whose scope is that reader.
- **Block-size defaults**: interleaved split across the full grid, coarsest kb that fits (perf focus: kb = Kt = 64).
  The measured breakdown shows that coarsest window is now the main cost of the operand path (one 192-tile window
  per W sender, read → barrier → handshake multicast in series), so refinement 2 co-tunes kb with D_stream / batch.
- **Per-core footprint**: `L1_mm = cap(A)·tA + cap(W)·tW + [nkb>1]·spill_pages·4096 + (D_fin·P + n_land·D_land·P + 1)·2048`.
  A/W terms scale with core_m/core_n (C, orientation) and with Kt (resident) or kb (stream); landing with G·C.

## Precision Baseline

`tests/ttnn/unit_tests/operations/matmul_reduce_scatter/test_matmul_reduce_scatter_precision_baseline.py`
(Linear, cluster_axis 1, G = 4, scatter_dim −1, 2 links, HiFi2; worst device of 8; all pass under `--dev`):

| Shape (A × W) | W dtype | K-blocks | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | got/true p5 / median / p95, mean |
|-------|----|----|-----|-------------|--------------|------------------|------|
| 256×512 × 512×512 | bf16 | 1 | 0.999991 | 0.0625 | 0.00711 | 0.00514 | 0.9873 / 0.9961 / 1.0069, 0.99724 |
| 256×512 × 512×512 | bf8b | 1 | 0.999991 | 0.0625 | 0.00709 | 0.00512 | 0.9873 / 1.0000 / 1.0069, 0.99725 |
| 512×1024 × 1024×2048 | bf16 | 1 | 0.999991 | 0.0625 | 0.00709 | 0.00513 | 0.9872 / 0.9961 / 1.0068, 0.99718 |
| 512×1024 × 1024×2048 | bf8b | 1 | 0.999991 | 0.0625 | 0.00709 | 0.00513 | 0.9873 / 1.0000 / 1.0069, 0.99723 |
| 640×2048 × 2048×7168 | bf16 | 1 | 0.999991 | 0.0625 | 0.00707 | 0.00513 | 0.9873 / 1.0000 / 1.0069, 0.99722 |
| 640×2048 × 2048×7168 | bf8b | 1 | 0.999991 | 0.0625 | 0.00708 | 0.00513 | 0.9872 / 1.0000 / 1.0069, 0.99723 |
| 640×2048 × 2048×7168 (kb = 2) | bf16 / bf8b | 32 | 0.999991 | 0.0625 | 0.00707 | 0.00513 | 0.9873 / 1.0000 / 1.0069, 0.99722 |
| 640×8448 × 8448×7168 | bf16 | 8 | 0.999991 | 0.0625 | 0.00708 | 0.00512 | 0.9872 / 1.0000 / 1.0069, 0.99722 |
| 640×8448 × 8448×7168 | bf8b | 22 | 0.999991 | 0.0625 | 0.00707 | 0.00512 | 0.9872 / 0.9961 / 1.0069, 0.99721 |
| 2560×8448 × 8448×7168 (G = 2, sd −2, kb = 4 / 1, probe) | bf16 | 66 / 264 | — | — | — | 0.0049 (was 0.0161 / 0.054) | median 1.0000 (was 0.986 / 0.953) |

**Assessment**: every shape sits at the bf16 output floor (rel-RMS ≈ 0.0051, independent of K, K-block count and
weight dtype), far inside the tolerances. The median ratio snaps to 1 or −1 bf16 ulp because the reference is
bf16-rounded too. The mean got/true is a constant 0.9972 on every shape and K: a fixed rounding bias of the bf16 pack
(≈ half an ulp toward zero), not K-dependent, so not structural — a K-dependent shift is what the spill bug produced.
**Recommended tolerances**: defaults hold (`helpers.TOLERANCES`: bf16 (0.999, 0.02), bf8b (0.998, 0.03)).

## Verifier CLI Summary

Final golden run on the committed code (`/tmp/mrs_golden4`, 1260 cells):

- supported_pass: 485
- xfail_expected: 769 (all `dtype = bfloat8_b` or `weight_dtype = bfloat4_b`: refinement 1)
- invalid_skipped: 0
- supported_fail: 0 (was 334: 330 L1-profiling underflow, 4 spill scale bug)
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 6 (`test_regression.py` rank-identity / block-placement / determinism: passed, untagged by design)

Acceptance (69 passed, 9 skipped: no wrap / G = 2) and precision baseline (10 passed) also ran on the final code,
under `--dev`.

## Perf baseline (device kernel time, `perf/verifier/breakdown.md`)

The flagged case (Kimi K2.7 o_proj, Ring G = 4, 1×4 TORUS_XY) **cannot run on this box** (no 4-device ring). On this
box it is measured through its Linear G = 4 stand-in (same shape, dtypes, scatter_dim, links, fidelity, datapath).
Without `CCL_PERF_NODEIDS` the harness falls back to the first runnable loose case, `kimi_k3_o_proj`, which xfails
until refinement 1 (activation bf8b).

| Case | fastest | slowest | SOL | measured / SOL | measured − SOL |
|---|---|---|---|---|---|
| flagged shape, Linear stand-in | 242.7 µs | 263.7 µs | 61.8 µs (matmul) | 3.93× | 180.9 µs |
| 640×3072×7168 HiFi3 (kimi_k3_kda_o_proj, Linear) | 379.7 µs | 388.9 µs | 139.0 µs (matmul) | 2.73× | 240.7 µs |

Per-stage (flagged shape, fastest chip): operand DRAM read + multicast alone 152.7 µs (dram term 40.1 → 3.8×);
matmul alone 83.5 µs (matmul 61.8 → 1.35×); transport alone 173.3 µs (eth 45.9 Line → 3.8×); local work 222.6 µs;
transport exposed in the full op 20.1 µs. Not dispatch-bound (gap 0.59 µs).

## Recommendations

- **Order of the perf work** (refinements 2–4): operand movement first (it alone sets the local critical path),
  then transport (hidden today but 2× the matmul floor, so it is the next wall), then the matmul knobs.
- **Ring re-measure**: the Ring schedule's perf (the flagged case as pinned) needs a box with a 4-device ring
  (QuietBox 2 or Galaxy axis 1). Functional Ring coverage on this box is the 1×8 / 8×1 snake-ring mocks (all pass).
  This is a finding for whoever owns that hardware, not a refinement.
- **Calculator vs measurement**: the design's calc ranked the perf-focus Ring case at 98.4 µs and the W-read leg at
  53.0 µs; measured legs are 2.9–3.8× those numbers. The calculator does not model the serial read → barrier →
  handshake multicast per window or the per-core serial port pull; refinements 2–3 should record their measured
  per-stage numbers next to the calculator's.
- **bf16 pack bias**: a constant −0.28% mean got/true from the fp32 → bf16 pack (every hop packs bf16). Inside every
  tolerance; no lever in scope. If a tighter perf case appears, the relay's pack rounding is where to look.
- **Unbuilt fallbacks** (no golden cell hits them): `C_short` (cutting a piece along its short side when even
  2C = long side does not fit) and landing credits (`D_land` < arrivals). Shapes beyond the corpus that need them
  raise ValueError instead of running. No OOM is reachable on the INPUTS today (largest footprint 1.39 MB of a 1.39 MB
  budget on 2560×8448×7168: `make_plan` clamps).
- **Dev-mode note**: the earlier "long-K hangs under `--dev`" was the spill overrun (Code Review 2), not a dispatch
  timeout; `--dev` LLK asserts are what found it, so keep running new spill / landing shapes under `--dev`.
