# Operation Requirements: g6_squeeze

## Definition
- **Formula**: `d = dim + n if dim < 0 else dim` (`shape[d] == 1`); `out[i_0..i_{d-1}, i_{d+1}..i_{n-1}] = x[i_0..i_{d-1}, 0, i_{d+1}..i_{n-1}]`; equivalently `out_flat[p] = x_flat[p]`, bit-identical.
- **PyTorch Reference**: `def pytorch_g6_squeeze(x, dim): return torch.squeeze(x, dim)`
- **Import Path**: `from ttnn.operations.g6_squeeze import g6_squeeze`
- **Function Signature**: `g6_squeeze(input_tensor: ttnn.Tensor, dim: int) -> ttnn.Tensor` (rank 3–5 in, DRAM interleaved, output takes the input's dtype / layout / memory config)

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape (verifier)**: `TARGET == SUPPORTED` (dtype = [bfloat16], layout = [TILE, ROW_MAJOR]; `INVALID = []`), so there is **no generality candidate**: `TARGET − SUPPORTED = ∅`, and `xfail_expected = 0`. Per the cadence rule, a queue whose generality candidates are exhausted is all perf. Every entry below is `**Type**: perf`, targets a `LOOSE_CASES`-flagged shape/class, and is gated on measured device-ns with bit-exactness unchanged.
>
> **Measurement baseline (Phase 0, Blackhole p150, 110 cores, golden device-kernel ns)**: c1 66.5 µs · c2 8.8 · c5 76.8 · c18 1.9 · c19 1.8 · c20 271 · c22 282 µs (TILE); c6 3.4 · c7 24.2 · c10 89.8 · c23 11.9 · c12 369 · c13 185 · c14 763 · c15 367 · c27 1 692 · c28 3 517 · c29 1 715 · c17 9.2 µs (RM). Nominal chip DRAM bound used below: `2·P·A / 512 GB/s` (read + write); c17 is one page, so it is bound by **one bank** (~64 GB/s → ~8.2 µs), not the chip.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE_LAYOUT, ROW_MAJOR_LAYOUT]
- **SUPPORTED shape-derived axes**: none (rank 3–5, storage condition enforced as a ValueError, not an axis)
- **SUPPORTED op-specific axes**: none (`dim` rides in the scenario)
- **Cores**: full grid (`split_work_to_cores(grid, P, row_wise=True)`, bank-major q-ranges transposed over cores)
- **Compute config**: none (no compute kernel; bytes never touch DEST)
- **Regime**: R-copy-bank — one program, reader → `cb_stage` → writer, bank-local coalesced blocks
- **Golden baseline**: 21 / 21 SUPPORTED cells passing (verifier CLI: supported_pass 21, every loud category 0). The 14 regression tests are `no_axes_found`; 9 pass, and 5 refusal tests fail **only** under the eval runner's L1-capture harness (`peak_total=0` when the op correctly refuses before allocating) — they pass under `run_safe_pytest.sh` (see verification_report.md).

### [x] Refinement 1 — Speed up the perf-flagged TILE profile (c1)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags c1 `(1, 1, 2048, 3072)` bfloat16 TILE DRAM-interleaved, `dim=0`, as the mandatory perf target (gate: bit-exact; goal from the note: within 1.35× of the hardware bound, faster in every production case). Today: 66.5 µs for 25.2 MB moved (~378 GB/s, ≈1.35× of the nominal 49 µs bound — on the edge). The kernel is a pure DRAM stream on all 110 cores with **one block per core** (56 tiles/core ≤ `block_pages` cap 256), so inside a core the reader and writer fully serialize and the second `cb_stage` slot is idle on 102 of 110 cores. Co-tune the block surface the planner exposed and the stream's in-flight depth, using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`:
- `MIN_BLOCKS_PER_CORE` × `STAGE_DEPTH` (Overlap lamp; `double_buffer`), re-measured **together with** the core-order change that landed after the implementer's first sweep — whole tiles minimum, coarser amortizes;
- `trid_double_issue` (keep reads on the wire across the per-block barrier; depth 3–4) — reaches the same bandwidth with less L1;
- cores per bank / placement (`noc_placement`, `bank_stagger`; the `INTERLEAVE_BANKS_OVER_CORES` and a cores-per-bank cap are the existing knobs).
No SUPPORTED change. The same streaming path serves c5, c20/c21, c22 and the large RM cases; they are guards here, and the likely co-beneficiaries.

**Verifier notes**: Ledger finding folded here: on single-block cores the second slot (~112 KiB/core on c1) is dead capacity — the Overlap-lamp split (`block_pages = ceil(share / k)`) both trims it and buys overlap; settle the footprint by measurement, not by the budget. Keep the knobs single-sourced in `g6_squeeze_program_descriptor.py` (block_pages derived once, CT arg to both kernels); a new knob (trid depth, cores-per-bank) is one host constant, never a literal restated in a kernel. Any knob that changes the program must stay in the descriptor-cache key (`_cache_key`, BB-07). Re-check BB-05 (≤ 1 347 776 B L1) and BB-17 (few rectangular core ranges) for any core-count change.

**Done when**: measured device-kernel ns on c1 improves over 66.5 µs (bit-exact, golden green); no regression across the guard set — c22 (large TILE), c18 (tiny TILE), c6 (small RM), c28 (large RM), c17 (one page).

**Outcome**: c1 68.2 → ~59–62 µs (same-session A/B, BH p150, 110 cores; 25.2 MB at ≈420 GB/s), bit-exact, golden 21/21. Lever that won: `BANK_RUN_BYTES = 2048` — page order = superblocks of `run_pages·NB` page ids walked bank-major, so each core sweeps all 8 banks in 2 KiB coalesced runs instead of streaming one bank (c1 −12%, c22 290 → 238 µs, c5 76 → 66, c20 278 → 233, c28 3.42 → 2.41 ms, c29 1.68 → 1.22 ms, c27 1.66 → 1.22 ms, c14 780 → 613 µs, c12 368 → 311 µs, c10 94 → 81 µs, c7 23.4 → 21.1, c18 1.44 → 1.33, c6 2.94 → 2.87, c17 unchanged ≈8.8). Run sweep on c28: 1 KiB 2.51 / 2 KiB 2.40 / 4 KiB 2.54 / 8 KiB 2.75 / 32 KiB 2.99 ms. Plus `MIN_BLOCKS_PER_CORE = 2` (both slots live, c1 ≈ −4%, neutral elsewhere, halves the c1 footprint). Measured nulls: `MIN_BLOCKS_PER_CORE` × `STAGE_DEPTH` sweep 1–56 × 2–8 on the Phase-0 order (flat/worse), posted writes (flat; reverted for BB-03 completion semantics); `INTERLEAVE_BANKS_OVER_CORES` is now ±3% (kept on). Bottleneck now: DRAM — ablation on c1 gives read-only 33 µs (≈380 GB/s), write-only 42 µs (≈300 GB/s), full 59–62 µs, i.e. the write half binds and the combined rate is ≈82% of the 512 GB/s nominal. Next would be the write path (write ordering across banks / per-bank NoC endpoint choice); not tried here because writes alone already sit near the measured DRAM write rate. Refinement 3's c28 target (≤1.35× of 2.10 ms ≈ 2.84 ms) is already met at 2.41 ms.

### [x] Refinement 2 — Speed up the perf-flagged ROW_MAJOR profile (c6)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[1]` flags c6 `(1, 1, 66, 128, 32)` bfloat16 ROW_MAJOR DRAM-interleaved, `dim=0` — 16 896 rows of 64 B (1.08 MB moved) — as the flagged case of the ROW_MAJOR class (gate: bit-exact). Today 3.4 µs against a ~2.1 µs nominal bound: each of the 110 cores moves only ~9.8 KB, so the case is dominated by per-core launch / grid synchronization, not bandwidth. Speed it up using the relevant patterns in `ttnn/ttnn/operations/examples/master.md` — the planner's **Grid synchronization** lamp (a `MIN_BYTES_PER_CORE` host knob → `num_cores = min(grid, ceil(P·A / MIN_BYTES_PER_CORE))`, sweep 16–64 KiB) and bank affinity on the 64 B rows (`read_coalescing`: one core ↔ one bank's run). The tiny TILE cases c18 / c19 (80 cores × 1 tile, ~1.9 µs) sit in the same regime and should move with the same knob. No SUPPORTED change.

**Verifier notes**: This is a knob-turn on core-assignment (count), independent of Refinement 1's per-core stream levers; if Refinement 1 already introduced a cores-per-bank cap, extend that knob rather than adding a second one (DRY). The spec rule "number of cores MUST be the blocking decision's choice, not a limit imposed by the shape" is satisfied by a byte-based knob; keep `PLAN` reporting truthful (BB-08) if the core count becomes shape-dependent. c17 is **not** a target: one 262 144 B page lives in one bank and its output page in the same bank, so it is single-bank bound (~8.2 µs at ~64 GB/s vs 9.2 µs measured).

**Done when**: measured device-kernel ns on c6 improves over 3.4 µs (bit-exact, golden green); no regression across the guard set (c1, c22, c18, c28, c17).

**Outcome**: c6 is 3.4 µs (Phase 0) → ≈2.85 µs today (BH p150, 110 cores, bit-exact). That gain came from Refinement 1's `BANK_RUN_BYTES` / `MIN_BLOCKS_PER_CORE`; this refinement's own lever is a measured null. Lever landed: `MIN_BYTES_PER_CORE` host knob (`num_cores = min(grid, ceil(P·A / MIN_BYTES_PER_CORE))`, in the cache key), parked at `0` = whole grid, identical program. Every cap loses: c6 110 cores 2.80 µs vs 66 / 33 / 17 / 9 cores 3.74 / 3.40 / 3.65 / 3.93 µs; c18 80 cores 1.31 µs vs 40 / 20 / 10 / 5 cores 1.34–1.67 / 1.50–1.74 / 1.78 / 2.05 µs. Other nulls on c6: `MIN_BLOCKS_PER_CORE` {1,2,4} × `BANK_RUN_BYTES` {0,512,1K,2K,4K} all 2.7–3.0 µs, within noise of the default except 512 B/1 KiB runs, which are worse; swapping the reader and writer NoCs (reader NoC1, writer NoC0) c6 2.9 → 4.1 µs, c1 59 → 82 µs (removed). Bottleneck: DRAM rate, not launch or grid sync — c6 ablation with no NoC traffic 0.34 µs, reads only 1.85 µs (≈380 GB/s), writes only 2.2 µs (≈290 GB/s), full 2.85 µs (≈424 GB/s combined, the same rate as c1). Floor ≈ 0.34 µs + 1.08 MB / 512 GB/s ≈ 2.45 µs, so ≤14% headroom, all in the write half. Next would be raising the DRAM write rate (write issue order across banks, per-bank write coalescing beyond 2 KiB); not tried, because Refinement 1 already found writes near the measured DRAM write rate on c1, and the same limit binds here.

### [x] Refinement 3 — Speed up the large members of the flagged ROW_MAJOR class (c28)

**Type**: perf

**Goal**: the ROW_MAJOR class flagged by `LOOSE_CASES[1]` contains the op's largest cases, which stream at ~300–320 GB/s against ~378 GB/s on TILE: c28/c30 `(1, 1, 1026, 2048, 128)` 3 517 µs for 1.076 GB moved (≈1.67× of the nominal 2.10 ms bound, outside the note's 1.35× goal), c27 1 692 µs, c29 1 715 µs, c14 763 µs. Here every core issues ~10 blocks of 512 KiB (`block_pages` is capped by `STAGE_BUDGET_BYTES`, A = 128–512 B), so the per-core stream is long and multi-block: profile which side stalls (read barrier per block vs write flush per block) and close the gap to the TILE rate using the relevant patterns in `ttnn/ttnn/operations/examples/master.md` (`trid_double_issue` with ≥3 blocks in flight, `bank_stagger` issue order across the ~14 cores sharing a bank, block size × depth co-tune within the BB-05 budget — a smaller block with a deeper ring may beat two 512 KiB slots). Target shape: c28. No SUPPORTED change.

**Verifier notes**: Runs after Refinement 1 because the stream levers overlap: if Refinement 1's changes already bring c28 within ~1.35× of its bound, mark this `[x]` with the measurement and no code change. The `STAGE_BUDGET_BYTES` knob must stay ≤ 1 347 776 B (BB-05) and in the cache key if it becomes shape-dependent.

**Done when**: measured device-kernel ns on c28 improves over 3 517 µs (bit-exact, golden green); no regression across the guard set (c1, c22, c18, c6, c17).

**Outcome**: No code change, as the verifier note asks when Refinement 1 has already met the goal. c28 is 3 517 µs (Phase 0) → 2.41 ms today (BH p150, 110 cores, bit-exact). That is 1.15× of the 2.10 ms nominal bound (≈447 GB/s of combined DRAM traffic), inside the 1.35× goal. The gain came from Refinement 1's `BANK_RUN_BYTES = 2048` (2 KiB all-bank runs) plus `MIN_BLOCKS_PER_CORE = 2`. The refinement's block × depth co-tune, swept on the Refinement-1 page order, is a measured null: (`STAGE_DEPTH`, `STAGE_BUDGET_BYTES`) = (2, 1 MiB) 2.406 / 2.411, (3, 1 MiB) 2.412, (4, 1 MiB) 2.413, (8, 1 MiB) 2.425, (4, 256 KiB) 2.388, (2, 256 KiB) 2.396, (2, 1.25 MiB) 2.413, (2, 1 MiB, `MIN_BLOCKS_PER_CORE=1`) 2.412 ms, all within ±1% noise. Defaults stay (1 MiB, depth 2). The 1 MiB budget is also the largest swept value inside BB-05. Bottleneck: the DRAM rate, with the write half binding (same ablation result as c1 and c6 in Refinements 1 and 2). This shape moves so much data that per-block barrier/flush stalls are hidden: a 4× smaller block with a 2× deeper ring does not move it. Next would be the write path (`trid_double_issue` on writes, write issue order across banks). Not tried, because at ≈87% of nominal DRAM bandwidth the remaining ≤13% is below what a write-order lever has shown on c1.

### [ ] Refinement W1 — g6_squeeze answers every ttnn.squeeze call itself

**Type**: feature

**Goal**: `g6_squeeze` must take every call that `ttnn.squeeze` takes and return what `ttnn.squeeze` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.squeeze(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.squeeze` that its docstring (`help(ttnn.squeeze)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_squeeze_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.squeeze` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_squeeze` with the same result as `ttnn.squeeze`.
- `grep -n "ttnn\.squeeze(" ttnn/ttnn/operations/g6_squeeze/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.squeeze` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.
