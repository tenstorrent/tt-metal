# Operation Requirements: g6_chunk

## Definition
- **Formula**: `d = dim + r if dim < 0 else dim`, `S = ceil(N_d / chunks)`, `P = max(ceil(N_d / S), 1)`, `L_k = S` (k < P-1), `L_{P-1} = N_d - S(P-1)`; `piece_k[.., i_d, ..] = x[.., k*S + i_d, ..]`. A bit-exact copy with no arithmetic. P = 1 returns `[input_tensor]` with no program.
- **PyTorch Reference**: `[p.clone() for p in torch.chunk(x, chunks, dim)]`
- **Import Path**: `from ttnn.operations.g6_chunk import g6_chunk`
- **Function Signature**: `g6_chunk(input_tensor: ttnn.Tensor, chunks: int, dim: int = 0) -> list[ttnn.Tensor]`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED memory_config**: [dram_interleaved]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only
- **SUPPORTED op-specific scope**:
  - ranks 2–4;
  - every `dim` in [-r, r-1];
  - every `chunks ≥ 1` with tile-boundary cuts (shorter last piece and P < chunks included);
  - P ≤ `MAX_PIECES` = 256.
- **Cores**: full compute grid (11×10 on this BH board). Contiguous flat-page ranges come from `split_work_to_cores(row_wise=True)`: 110 cores on c1/c2 and 80 on c3.
- **Compute config**: none (data movement only, no compute kernel)
- **Golden baseline**:
  - With L1 capture off: 11/11, supported_pass 8, every loud category 0.
  - With the harness L1 capture on: 10/11. The `one_piece` loose case trips `L1ProfilingError: peak_total=0`, because P = 1 must allocate nothing by contract. This is escalated to the harness owner in `verification_report.md`, and it is not an op defect.
- **Device perf (Tracy)**:
  - **c1 (flagged)**: 86.0 µs, ≈ 439 GB/s, 1.17× the 512 GB/s DRAM floor.
  - **c2**: 337 µs, ≈ 448 GB/s.
  - **c3**: 1.36 µs (launch-bound).

**Generality queue: empty.** `TARGET − SUPPORTED = ∅` on every axis (dtype, layout, memory_config, alignment). `feature_spec.py` limits TARGET to the contract's production config (BB-22), and `INVALID = []`. No generality refinement can be filed, so under the 2:1 cadence the queue is perf only, on the flagged case.

### [x] Refinement 1 — Speed up the perf-flagged production chunk (c1)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` is flagged `attention: PERF FOCUS`.
- **Case**: x `(1, 1, 512, 18432)` bfloat16 TILE DRAM-interleaved, `chunks = 2`, `dim = -1` → 2 × `(1, 1, 512, 9216)`. It is graded `bit_exact`.
- **Goal**: faster than the incumbent (stock `ttnn.chunk`) on every production case, and within 1.35× of the hardware bound. The bound is 37.75 MB across DRAM, a ≈ 73.7 µs floor at 512 GB/s.
- **Today**: 86.0 µs (1.17×), so this pass targets the remaining gap. No SUPPORTED change.

The regime is DRAM-bound, a pure page permutation. The levers come from the DRAM-side and block-surface entries of `ttnn/ttnn/operations/examples/master.md`. The lead hypothesis is specific to c1, and is why the sibling `g6_split`'s flat result does not carry over:
- **Start-bank aliasing (op_design lamp L3, catalog `bank_stagger`).** c1 has `core_pages = 84 ≡ 4 (mod 8 DRAM banks)`, so the 86 group-1 cores all start their streams on banks {0, 4}. Rotate each core's start offset within its own range, or reorder its walk, so concurrent cores spread over all 8 banks. g6_split had `71 ≡ 7` and rotated for free.
- **Read/write bank coincidence.** Since `A_d = 576` and `T = 288` are both ≡ 0 (mod 8), every page's write bank (`q mod 8`) equals its read bank (`p mod 8`). Each core's reader and writer therefore chase each other on the same bank. Decorrelating them is worth measuring, e.g. offset the writer's in-block order, or walk the block in a bank-rotated order.
- **Block/depth co-tune (lamp L1, a knob-turn).** Use `BLOCK_TILES ∈ {8, 16, 32, 42, 84}` × `CB_DEPTH_BLOCKS ∈ {2, 3, 4}`. 84 is the coarsest block that fits c1, at one block per core. Keep whole-tile blocks, per the master.md granularity floor.
- Read-trid window (L4, `trid_double_issue`) only if the above leaves headroom. The sibling measured it flat.

Keep every knob single-source in `plan_work()` / host constants.

**Verifier notes**:
- **Only refinement in the queue.** It is the only one because no generality work exists.
- **Expect a small gain.** The op already sits at ~86% of spec bandwidth, and the noise band is 2–3% (`eval/prompts/perf_rules.txt`). Keep or revert each lever on its own measurement.
- **How to measure.**
  - Use `tests/ttnn/unit_tests/operations/g6_chunk/test_g6_chunk_perf_bench.py` under `scripts/run_safe_pytest.sh --profile --no-py-zones`.
  - Read DEVICE KERNEL DURATION of the GenericOpDeviceOperation rows (3 calls per case).
  - Record stock `ttnn.chunk` device time for c1/c2/c3 once, as the incumbent baseline the lead's goal names.
- **c3 grid cap (lamp L2) is out of scope.** c3 is not flagged, so it is a guard shape here, not a target.
- **Golden `one_piece` L1-capture failure.** It is pre-existing and harness-side; see `verification_report.md`. It is not this refinement's concern; judge "golden green" with `EVAL_CAPTURE_L1=0` until the harness is fixed.

**Done when**: one of these holds.
- **(a) A lever lands.**
  - It shows a device-ns win beyond the 3% noise band on c1.
  - c1 stays bit-exact, and the golden suite is green (11/11 with `EVAL_CAPTURE_L1=0`).
  - There is no regression on the guard set. There is one kernel path × TILE × DRAM-interleaved, so the guard set is c2 (the other > 32-tile production case, 336 pages per core), c3 (80 tiles, launch-bound) and the dim −2 form of c1 (`d4 = 2`, `T = 8`; a different routing pattern).
- **(b) Every lever is measured and reverted.** Every lever named above is measured, with before/after device-ns recorded in `changelog.md` and the incumbent's time noted. This establishes that c1 is at its practical DRAM bound.
- **Outcome**: Every lever was measured on c1 and kept as a live host knob in `g6_chunk_program_descriptor.py`, defaulted to the Phase-0 behaviour.
  - Default c1 is 85.9 µs, against 86.0 µs before (c2 337.5 µs, c3 1.34 µs, unchanged).
  - Stock `ttnn.chunk` (the incumbent, two Slice ops) takes 100.2 µs on c1, 405 µs on c2 and 2.37 µs on c3. g6_chunk already beats it by 1.17×, 1.20× and 1.77×.
  - `BANK_STAGGER` gave 86.0 µs; `WRITE_BLOCK_ROTATE = 8` gave 86.5 µs; both together (rotate 4) gave 86.6 µs.
  - The block/depth sweep {8, 16, 32, 42, 84} × {1, 2, 3, 4} spanned 85.6–89.3 µs. None of these beat the 3% noise band.
  - Ablation of c1: read-only took 48.8 µs (387 GB/s, NoC0) and write-only 62.9 µs (300 GB/s, NoC1). Both halves match the NoC estimator's 110-core interleaved DRAM ceilings (≈ 398 GB/s read on NoC0, ≈ 312 GB/s write on NoC1).
  - NoC swap: writes on NoC0 took 106 µs and reads on NoC1 took 76.7 µs, so the default NoC assignment is the best one.
  - **Bottleneck**: the DRAM / NoC endpoint ceiling for the combined read+write stream, 439 GB/s (86% of spec).
  - **Not tried**: the read-trid window (L4). It is issue-side, the sibling op measured it flat, and the reader is not the binding half. Splitting writes over both NoCs would need DM_DYNAMIC_NOC, and NoC0 is already saturated by reads.

### [~] Refinement 2 — g6_chunk answers every ttnn.chunk call itself

**Type**: feature

**Goal**: `g6_chunk` must take every call that `ttnn.chunk` takes and return what `ttnn.chunk` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.chunk(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.chunk` that its docstring (`help(ttnn.chunk)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_chunk_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.chunk` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_chunk` with the same result as `ttnn.chunk`.
- `grep -n "ttnn\.chunk(" ttnn/ttnn/operations/g6_chunk/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.chunk` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.
- **Outcome**: Every call form of `ttnn_unit_test_refusals.md` and of the 275-case grid in `test_g6_chunk_ttnn_calls.py` is answered bit-exactly with stock's shape / padded shape / dtype / layout / memory config / view-ness, or raises stock's error kind; ttnn's own chunk tests pass through the shim with 0 refusals; golden 11/11; no A/B case slower than stock (1.04×–5.1× faster; see changelog). Partial because three call classes stock answers still raise: P > 256 pieces, ROW_MAJOR rows above the L1 staging budget, nd-only sharded memory configs → Refinement 2b.

### [x] Refinement 2b — chunk calls with more than 256 pieces, oversized rows, nd-only sharding

**Type**: feature

**Goal**: close the three classes of `ttnn.chunk` calls Refinement 2 still refuses with RuntimeError:
- **P > MAX_PIECES (256)**: piece base addresses travel as writer common runtime args (one word per piece; tt-metal's per-kernel runtime-arg budget is 341 words). Lever: give each core only the addresses of the pieces its range touches as unique RT args (page_route / tile_shift ranges touch a contiguous piece range unless they span an outer slab), and split row_split work 2-D over (row block × piece range) so no core needs more than a budgeted window of addresses; the design's deferred "L1 piece-address table" is the alternative if a single core must address every piece.
- **ROW_MAJOR rows above the L1 staging budget** (≈ 650 KB, `_check_footprint`): stream a row in column blocks (page_route: split the page transfer; row_split: segment-at-a-time staging) instead of staging whole rows.
- **nd-sharded memory config without a 2D shard spec**: derive the pieces' ND shard spec the way stock does (probe it black-box) and address pages through TensorAccessor as today.

**Done when**: each class has cases in `test_g6_chunk_ttnn_calls.py` that match `ttnn.chunk` (or its error kind), with the Refinement 2 suite still green and no A/B case slower than stock.
- **Outcome**: All three classes are answered bit-exactly against `ttnn.chunk` (66 new cases in `test_g6_chunk_ttnn_calls.py`; the whole file, 341 cases, and `test_g6_chunk.py` are green; golden 11/11).
  - **P > 256**: the 341-word cap was the stale portable floor. tt-metal enforces 4096 words of unique + common RT args per Tensix kernel, so up to `MAX_PIECES = 4080` addresses stay common args. Above that the writer is windowed: tile_shift and the new seg regime walk pieces piece-major, a tile-aligned TILE cut runs on the tile_shift kernels as all-direct copies, and each core gets only its contiguous piece window as per-core args. There is no P cap left.
  - **Oversized rows**: regime `seg` streams piece-row chunks of ≤ 32 KiB with aligned reads and an in-place realign. Footprint ≤ 131 KiB for any row length; it is used only where whole-row staging would exceed the L1 budget.
  - **ND-only sharding**: pieces get stock's per-dim re-derived ND shard (`ceil(piece_i / x_shards_i)`, tile-rounded for TILE). The row writer gained a route mode for a ROW_MAJOR batch cut whose piece pages differ from x's.
  - **A/B vs stock (device ns)**: the 15 prior paths are unchanged. New cases: seg 1.26×–6.9× faster, P = 300 cases 12×–70× faster (stock launches one op per piece).
