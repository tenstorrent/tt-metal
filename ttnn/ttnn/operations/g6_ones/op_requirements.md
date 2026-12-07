# Operation Requirements: g6_ones

## Definition
- **Formula**: `out[i] = 1` for every logical index `i`, stored as the bit pattern of 1 in `dtype` (bfloat16 `0x3F80`, float32 `0x3F800000`, uint32 `0x00000001`). Tile padding is unspecified.
- **PyTorch Reference**: `torch.ones(tuple(shape), dtype=dtype)` (`eval/golden_tests/g6_ones/helpers.py:pytorch_g6_ones`)
- **Import Path**: `from ttnn.operations.g6_ones import g6_ones`
- **Function Signature**: `g6_ones(shape, *, dtype: ttnn.DataType, layout: ttnn.Layout, device: ttnn.MeshDevice, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE_LAYOUT]
- **SUPPORTED shape-derived axes**: none. The spec forbids size/shape/rank/alignment axes.
- **SUPPORTED op-specific axes**: none. `memory_config` ∈ {None, DRAM interleaved} is validated as an argument, not as an axis.
- **Cores**: the full grid. The flat page axis is split by `split_work_to_cores(row_wise=True)` over `min(grid, ceil(num_pages / MIN_PAGES_PER_CORE))` cores. c2 and c3 run on 110/110 cores.
- **Kernel**: writer only (BRISC/NoC1). Each core fills one L1 page of ones (`fill_l1_range<4>`), writes its contiguous page range back-to-back, then runs one barrier.
- **Compute config**: none (no arithmetic).
- **Golden baseline**: 14 / 20 cells passing. The remaining 6 are `xfail_expected`: c3 fp32 TILE ×3, c4 uint32 RM ×3.
- **Perf baseline (device kernel ns)**: c2 12 073 ns; c3 5 059 ns, measured with `validate()` bypassed (`tests/ttnn/unit_tests/operations/g6_ones/_op_bench.py`).

### [x] Refinement 1 — Numerical formats: float32 + uint32

**Goal**:
- Add `ttnn.float32` and `ttnn.uint32` to `SUPPORTED["dtype"]`.
- The dtype reaches the kernel only as the CT `one_word` (host `ONE_WORD` table, already populated) and the buffer's page size.
- This admits c3 `(1, 1, 1, 5120)` fp32 TILE (H = 1, 31 padding rows per tile; page count comes from `out.buffer_num_pages()`). c3 is the full contract of perf target 1: fp32, TILE, DRAM interleaved, no fidelity or DEST knob.
- It moves the three c3 cells from `xfail_expected` to `supported_pass`.
- uint32's only contracted case is ROW_MAJOR (c4), so its cells pass once Refinement 2 lands.
- There is no `compute_kernel_config`: the op has no compute kernel and the spec says none exists. There is no intermediate CB format to set beyond the one source CB, whose format follows `out.dtype`.
- Do not add an EXCLUSIONS entry.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- The verifier's probe (`probes/probe_002.py`) already got 0 wrong elements on c3 by dispatching the descriptor directly. Expect zero kernel changes: SUPPORTED edit, golden cells, precision baseline.
- This must land before Refinement 3. Perf measures fp32 TILE c3 exactly and may not use a bf16 stand-in.
- Knob-turn (the CT word), so it is not standalone work in kind. It is filed separately from R2 only because it is the perf-1 unlock and has its own skill. One pass may land R1 and R2 together.

**Done when**:
- The three c3 golden cells pass (cartesian, loose0 perf, loose6 dirty-destination).
- `test_g6_ones_precision_baseline.py[c3]` passes bit-exact.
- `verify_supported` shows 0 loud categories.

### [x] Refinement 2 — ROW_MAJOR layout

**Goal**:
- Add `ttnn.ROW_MAJOR_LAYOUT` to `SUPPORTED["layout"]`.
- In RM a page is one row of the last dim. c4 `(1, 1, 1024)` uint32 is one 4096 B page.
- The writer already passes `size = page_size_bytes` explicitly. The source region is `align_up(page_size, dram_alignment)`, so a non-aligned row is never over-written past its end.
- Handle RM natively in the kernel. No `ttnn.to_layout` / `tilize` / `untilize` or any host transform (spec MUST).
- This moves the three c4 cells (uint32 RM) from `xfail_expected` to passing, which completes TARGET.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- Depends on R1 for uint32, because the only RM case is uint32.
- The probe got 0 wrong elements on c4, so expect no kernel change.
- c4 has one page. It runs on one core because `num_cores = min(grid, num_pages)` (the blocking decision, not a shape limit). Do not split the page across cores: R-subpage was rejected in the design.
- No wrapper escape hatch is needed or allowed.

**Done when**:
- The three c4 golden cells pass.
- The golden suite is 20/20 with 0 loud categories.
- `test_g6_ones_precision_baseline.py[c4]` passes bit-exact.

### [x] Refinement 3 — Speed up the perf-flagged c3 profile (cheap knobs)

**Type**: perf

**Goal**:
- `feature_spec.LOOSE_CASES[0]` flags c3 `(1, 1, 1, 5120)`, float32, TILE, DRAM interleaved as the **mandatory perf target**. Goal: faster than stock ttnn and within 1.35× of the hardware bound, one program, each page written once. Gate: exact.
- Baseline: 5 059 ns device kernel on 110 cores with 1–2 pages each. That is about 130 GB/s against about 261 GB/s that c2 already reaches. c3 is fixed-cost-bound: launch, the 4 KB L1 fill, one write round trip and the final barrier per core.
- Co-tune the knobs the planner already exposed, together with the cheap levers from `ttnn/ttnn/operations/examples/master.md`:
  - `MIN_PAGES_PER_CORE` ∈ {2, 4, 8}: fewer cores, more pages each (the design's grid-synchronization lamp).
  - Posted writes plus `noc_async_posted_writes_flushed()` before return. BB-03 still holds.
  - Core placement: `ROW_WISE` / a diagonal order (`noc_placement`).
  - Rotated walk start (`bank_stagger`).
- Classify first (`/perf-measure` ablation: stub the writes, keep the fill and barrier). A lever aimed at the wrong bound is a no-op.
- No SUPPORTED change.

**Done when**:
- Measured device-ns improves on c3 beyond the 2–3 % noise band, moving toward the 1.35×-of-bound goal.
- c3 stays bit-exact and the golden suite stays green.
- No regression on the guard set. The op has one kernel path, so the guard set is one representative per dtype × layout: c2 bf16 TILE (the large-output regime) and c4 uint32 RM (functional only; it is under 32 tiles).

**Outcome**: c3 device kernel time went from ~4990 ns (median of 4 runs, 4873–5318) to ~3000 ns (2967–3049), 1.66× faster. Stock `ttnn.ones` takes ~3900 ns on c3, so c3 is now ~1.3× faster than stock. c2 is unchanged within noise: 11.0–11.9k before, 11.0–11.4k after. Ablation (old kernel, c3): full 4990, writes stubbed 1500, fill stubbed 2560, both stubbed 280. The 4 KB RISC fill ran in series ahead of the writes and was ~half the wall time. Two levers won and stay on: (1) an unrolled fill loop (4990 → ~3700); (2) the `WRITE_CHUNK_BYTES` = 1024 knob, which fills only 1 KB and writes each page as ⌈page/1 KB⌉ writes from it (→ ~3000). The chunk knob is gated to ≤ `WRITE_CHUNK_MAX_CORE_PAGES` = 4 pages per core, because on c2 it measured 1–3 % slower. These levers are measured and left at their trivial default, because each landed inside the noise band on top of the chunk: `POSTED_WRITES` (2863; it also weakens the BB-03 completion point from acked to departed), `BANK_STAGGER` (2952), `MIN_PAGES_PER_CORE` = 2/4/8 (3026 at 2; 2/4/8 were all worse than 1 before the chunk), and `ROW_WISE` = False (2928). A pipelined fill (write each filled chunk while the next one is being filled) reached ~3100 and was dropped in favour of the simpler, faster small source. The bottleneck now is the writes themselves: ~110 cores × 1–2 × 4 KB in flight plus launch, where the fill-stubbed floor was ~2560 ns. Next to try: R4's longer per-bank transfers and splitting writes over both RISCs/NoCs. Not tried here because they are R4's scope.

### [x] Refinement 4 — Speed up c3 further: fewer, larger write transactions

**Type**: perf

**Goal**:
- Continue on the flagged c3 case, using whatever remains after R3, with the ⭐⭐ T2 transfer-shape levers in `ttnn/ttnn/operations/examples/master.md`.
- Raise `SOURCE_PAGES` and build the design's deferred **R-bankrun** regime: pages contiguous within one DRAM bank written as one longer transfer, up to the 16 KB burst. This is a knob-turn: `source_pages` is already a CT arg, and the work stays (start, count) RT args.
- If ablation shows BRISC is issue-bound, split each core's range across both data-movement RISCs (`split_reader`, applied to writes, with the second kernel on NoC0).
- One phase covers both levers because both reshape the write stream of the same single kernel. Keep only measured wins.
- No SUPPORTED change.

**Done when**:
- Measured device-ns on c3 improves on R3's result beyond noise, and c3 stays bit-exact.
- The golden suite stays green.
- No regression on the guard set (c2 bf16 TILE, c4 uint32 RM).
- If neither lever wins, record the null result with numbers in the changelog and revert byte-for-byte.

**Outcome**: c3 went from ~3010 ns (R3) to ~2360 ns (2359/2365/2366), 1.28× faster. Stock `ttnn.ones` is ~3900 ns, so c3 is now 1.65× faster than stock. c2 also improved, from ~11.1k to ~9.4k ns (9377–9581). The winner is the second writer: `NUM_WRITERS` = 2 puts the same kernel on NCRISC/NoC0 next to BRISC/NoC1, and each takes half of the core's write units. On its own it took c3 3010 → 2490 and c2 11.1k → 9.4k. This is not because BRISC was issue-bound: with only 4–8 writes per core, both NoCs' ingress into the DRAM endpoints now carry the traffic. The second lever was re-tuning the existing chunk knob to `WRITE_CHUNK_BYTES` = 512 (1024 → 512), which with two writers took c3 2490 → ~2360. 256 measured 2530, so 512 is the setting. R-bankrun is built and parked off: `BANK_MAJOR` gives bank-major page enumeration and coalesces same-bank contiguous pages into one write of up to `SOURCE_PAGES` pages. It measured slower every way: c3 3029 chunked, 4530 with 8 KB runs on 80 cores, 6733 with 16 KB runs on 40 cores; c2 9.4k → 14.1k. The bank-major ranges put the whole grid on 1–2 banks at a time, and filling a large source costs more than the transactions it saves. `POSTED_WRITES` on top of the new defaults measured 2038 ns (−14 %). It stays parked because the end-of-kernel completion point weakens from acked to departed (BB-03). `BANK_STAGGER` measured 2453 and `MIN_PAGES_PER_CORE` = 2 measured 2778; both are worse. The bottleneck now is per-core write latency plus launch: each core has 1–2 pages, and the earlier floor with both stages stubbed was ~280 ns. Next to try: posted writes with a final non-posted fence write (keeping the acked completion point) to capture the ~300 ns that `POSTED_WRITES` shows. I did not do it here because it changes the completion protocol, which is outside this refinement's transfer-shape scope.

### [x] Refinement 5 — g6_ones answers every ttnn.ones call itself

**Type**: feature

**Goal**: `g6_ones` must take every call that `ttnn.ones` takes and return what `ttnn.ones` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.ones(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.ones` that its docstring (`help(ttnn.ones)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_ones_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.ones` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_ones` with the same result as `ttnn.ones`.
- `grep -n "ttnn\.ones(" ttnn/ttnn/operations/g6_ones/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.ones` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.

**Outcome**: every refusal-file form and the 128-case grid of `test_g6_ones_ttnn_calls.py` match `ttnn.ones` exactly; the shim over ttnn's own `ttnn.ones` tests counts 19 calls, 0 refusals. A/B (median of 11, device ns, op / stock): c2 9635 / 17134, c3 2461 / 4030, bf16 TILE L1 3197 / 5708. Stock launches no program for the other measured cases (c1, c4, bfp8/bfp4, int32, uint8, RM, L1 / DRAM sharded), so none ties or loses. The pre-existing DRAM-interleaved cases are unchanged within noise. Remaining headroom: DRAM-sharded fill (2 MB in 11.6 µs, about 180 GB/s, against about 330 GB/s interleaved) concentrates neighbouring cores on one bank. A bank-interleaved region walk would spread them; it was not tried because stock launches no program there.
