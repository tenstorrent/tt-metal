# Operation Requirements: g6_triu

## Definition
- **Formula**: `out[..., i, j] = x[..., i, j]` (bit copy) if `j - i >= diagonal`, else `+0.0` (0x0000)
- **PyTorch Reference**: `torch.triu(x, diagonal)`
- **Import Path**: `from ttnn.operations.g6_triu import g6_triu`
- **Function Signature**: `g6_triu(input_tensor: ttnn.Tensor, diagonal: int = 0) -> ttnn.Tensor`. The input
  is (1, 1, H, W), bf16, TILE, DRAM interleaved, with H and W multiples of 32. `diagonal` is any Python int,
  clamped to `[-H, W]`.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape**: `TARGET − SUPPORTED = ∅`. dtype {bfloat16} and layout {TILE} are both supported at Phase 0,
> INVALID is empty, and EXCLUSIONS is empty, so there are no generality refinements. Under the 2:1 cadence, once
> generality is exhausted every remaining phase is perf. Every perf refinement targets the **flagged** loose
> case, `feature_spec.LOOSE_CASES[0]`:
> - c1: (1, 1, 512, 512), bf16, TILE, DRAM interleaved, `diagonal = 1`
> - perf goal: faster than stock ttnn and within 1.35x of the hardware bound
> - gate: `exact`
>
> This exact config is already fully in SUPPORTED. There is no compute config to match: the op does no arithmetic.
>
> **Measurement rules** (`eval/prompts/perf_rules.txt`):
> - Only cells of more than 32 tiles are measured, so c3 only has to stay green.
> - A device-ns difference within ~2–3% is noise.
> - **Guard set**: one representative per distinct kernel path × layout × placement. There is one layout and one
>   placement, so the paths are:
>   - c2 (2048², d1): the many-tiles-per-core path
>   - c4 (512², d0): same shape as c1 with a different `d`, so a different class mix
>   - c3 (32², d0): the one-core edge-tile path; correctness only

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE_LAYOUT]
- **SUPPORTED shape-derived axes**: none. The op takes any (1, 1, H, W) with H and W multiples of 32,
  H != W allowed.
- **SUPPORTED op-specific axes**: `diagonal`, any int (runtime arg, host-clamped).
- **Cores**: full grid. `num_cores = min(110, ceil(total_tiles / MIN_TILES_PER_CORE))`, cyclic tile→core split,
  cores taken row-wise.
- **Compute config**: none (no compute kernel; bit copy via data movement).
- **Golden baseline**: 23 / 23 passing (11 supported_pass + 12 regression rows; graded with `EVAL_CAPTURE_L1=0`,
  see the harness finding in verification_report.md).
- **Device ns**: c1 ≈ 4.1 us, c4 ≈ 4.0 us, c2 ≈ 36.3 us, c3 ≈ 3.0 us.

### [x] Refinement 1 — Co-tune the exposed host knobs on the flagged c1 profile

**Type**: perf

**Goal**: speed up `LOOSE_CASES[0]` (c1, 512², d1, perf focus; goal: within 1.35x of the hardware bound,
exact gate) by turning the knobs the planner already exposed in `g6_triu_program_descriptor.py`. These are
knob-turns: no kernel restructure and no SUPPORTED change.

Why c1 is slow now: it puts ~2–3 tiles on each of 110 cores. Its 4.1 us is far above its bandwidth bound
(~0.8 MB), so per-core fixed cost (launch, RT args, first-read latency) and the read→write chain on each core
dominate.

Levers to sweep (the design's perf lamps; catalog `ttnn/ttnn/operations/examples/master.md`, all ⭐ T1-sized
here):
- `MIN_TILES_PER_CORE` ∈ {1, 2, 4, 8}: fewer cores, more tiles each (the "grid synchronization" lamp).
- **Core assignment**: cyclic (current) vs contiguous `split_work_to_cores(..., row_wise=True)` ranges, and/or a
  bank-staggered start (`bank_stagger`, `noc_placement`). If contiguous wins, expose it as a host switch with
  one source of truth rather than replacing cyclic, because cyclic balances reads on c2.
- `BLOCK_TILES_REQUEST` × `CB_DEPTH_BLOCKS` (`double_buffer`). Stay at whole tiles, ~4–8 tiles per block once a
  core holds enough tiles to have more than one block. This mainly matters for whatever `MIN_TILES_PER_CORE`
  wins, and for the c2 guard.

Pick the plan per shape from the knobs if one setting does not win everywhere. The plan stays reportable via
`g6_triu_plan()` (BB-08). Every knob keeps its single host source.

**Verifier notes**: this is the cheapest phase, so it goes first. Its outcome (the per-core tile count c1 runs
at) decides whether R2's cross-RISC split has anything to split. Keep `test_g6_triu_debug.py::test_knobs` green.
If a chosen setting makes a new kernel path the default, add a knob case there.

**Done when**:
- measured device-ns on c1 improves beyond noise (>3%);
- the golden suite is green and bit-exact;
- c2 and c4 show no regression beyond noise, and c3 passes.

**Outcome**: new defaults `MIN_TILES_PER_CORE=4` (c1/c4 run on 64 cores x 4 tiles) and `CORE_ASSIGNMENT="contiguous"` (new host knob; cyclic kept live). Device-ns medians of 3 runs, old → new: c1 3825 → 3525 (−7.8%), c4 3788 → 3493 (−7.8%), c2 36.0 → 33.8 us (−6.0%); c3 and the golden suite (23/23) are green and bit-exact. Swept: min_tiles {1..6, 8} x {cyclic, contiguous}; block {whole, 2, 4, 8, 16} x depth {2, 3}. Block size and depth sit inside the ~3% noise band on c1 and c2, so `BLOCK_TILES_REQUEST=None` (whole assignment) stays. c1 is still ≈2.2x its bandwidth bound (802816 B ≈ 1.6 us at DRAM peak), and every core-count setting lands at 3.5–4.0 us. That points at fixed per-core latency (launch plus the serial read→barrier→write chain), not bandwidth. Next: R2 (move zero writes onto the idle NCRISC) and R3 (per-tile read retirement). Neither was tried here because both are kernel changes, outside this knob-turn's scope.

### [x] Refinement 2 — Rebalance c1's work across the two data-movement RISCs

**Type**: perf

**Goal**: speed up `LOOSE_CASES[0]` (c1, 512², d1; same goal and gate) by moving work off the critical RISC.

Today the writer (BRISC / NoC1) issues **every** output write: zero tiles plus keep/edge tiles. NCRISC goes
idle after its reads and its edge masking. Levers from the design's perf lamps (catalog `split_reader`,
`noc_placement`; ⭐⭐ T2):
- **Zero-write RISC**: let the reader issue the zero-tile writes of its block on NoC0, either all of them or a
  host-chosen share. The source is the core-local zero page, so the reader needs that page too: it builds it,
  or a host knob decides which RISC owns `prepare_zero_page`.
- **Edge-clear placement**: clear edge rows on the writer just before its write instead of after the reader's
  barrier, or split the clear between the two RISCs.

Expose each change as a host knob with a single source, defaulting to whatever measures best, so a bad lever
can be turned off without a code revert.

**Verifier notes**:
- Measure first which RISC is on c1's critical path (device profiler zones per RISC). The catalog is explicit
  that `split_reader` does nothing unless a DM RISC is the bottleneck.
- BB-03: any writes the reader now issues must be retired with a write barrier before the reader returns.
- BB-06: a zero page built on the reader must be complete (zero-write barrier) before its first write.
- Keep the classifier shared, so the reader and writer still agree on every tile's class and owner.

**Done when**:
- measured device-ns on c1 improves beyond noise over the R1 result;
- the golden suite is green and bit-exact;
- c2 and c4 show no regression, and c3 passes.

**Outcome**: new defaults `EDGE_MASK_RISC="split"`, `READER_NZ_SHARE=2` (of `SHARE_DEN=4`), `READER_ZERO_SHARE=0`. Device-ns medians of 3 runs, R1 → R2: c1 3570 → 2799 (−21.6%), c4 3493 → 2693 (−22.9%), c2 34.4 → 31.0 us (−10.1%); c3 and the golden test file (11/11) are green and bit-exact. Measured first (per-RISC durations): c1's critical stage was the RISC-V edge clear on the diagonal cores (≈1.8 us; NCRISC fell 3.2 → 1.4 us when the mask moved off it), not NoC issue. The win comes from splitting each edge tile: the reader clears and writes rows 0–15 on NoC0, the writer rows 16–31 on NoC1, and fully-zero faces are written from each RISC's zero page instead of being cleared. c2 is writer-bound (BRISC 34 us vs NCRISC 20 us), and the reader writing half the keep tiles balances it. Reader-side zero-tile writes (`READER_ZERO_SHARE` > 0) were +12–35% slower on c1, so they are parked at 0 as a live knob. c1 is now ≈1.75x its ≈1.6 us bandwidth bound, with BRISC ≈ NCRISC ≈ 2.8 us: the per-core serial read→barrier→write latency chain binds. Next: R3 (per-tile / trid read retirement, issue order). It was not tried here because it is a different lever with its own heading.

### [x] Refinement 3 — Keep more bytes in flight on c1 (barrier granularity + issue order)

**Type**: perf

**Goal**: speed up `LOOSE_CASES[0]` (c1, 512², d1; same goal and gate) by attacking the NoC idle time left after
R1 and R2. Levers (catalog `ttnn/ttnn/operations/examples/master.md`; ⭐⭐ T2):
- **Retire reads per tile or per transaction id** (`trid_double_issue`) instead of one drain-everything barrier
  per block, so the writer can start on the first landed keep/edge tile while later reads are still in flight.
  This needs a per-tile hand-off (CB push per slot, or a trid ring).
- **Issue order inside a core's list**: read the keep/edge tiles first, then interleave the zero-tile writes.
  Alternatively, rotate the start so concurrently issued requests from the grid land on different DRAM banks
  (`bank_stagger`).

Gate on headroom: if R1/R2 leave c1 within ~1.35x of its measured latency floor, use `/perf-ceiling-dm` to
check, and if there is no headroom, record that in the changelog and tick `[x]` with the measurement as evidence
rather than forcing a lever.

**Verifier notes**:
- Read the `trid_double_issue` README before writing the trid ring: the CB write pointer lags in-flight blocks.
- A per-tile push changes the nominal push/pop quantum. The ring-wrap invariant (pushes and pops always the same
  fixed count) must still hold; update `l1_ledger.md` if the CB live set changes.

**Done when**:
- measured device-ns on c1 improves beyond noise over the R2 result, or a recorded headroom measurement shows
  none is left;
- the golden suite is green and bit-exact;
- c2 and c4 show no regression, and c3 passes.

**Outcome**: headroom gate measured, one lever landed, one measured null. Ablation floors on c1's own plan (64 cores x 4 tiles, same CBs/args; `test_g6_triu_ablation.py`, medians of 12): empty 0.2–0.34 us, read-only 1.78 us, write-only 2.52 us, plain read→barrier→write memcpy chain 3.02 us. c1's critical cores are the row-0 all-keep cores, i.e. exactly that memcpy chain, and triu already runs at ≈2.70–2.81 us, at or below the floor of its own critical-core shape. (1) **Per-tile / trid read retirement**: on the memcpy floor, per-tile trid hand-off 3029 vs block barrier 3020 ns, and reader-writes-as-it-lands 4565 vs 4558 ns, so it is null: 4 x 2 KB reads land within noise of each other, and barrier granularity does not bind. It was not ported into the op kernels; the floor shows no headroom for it. (2) **Bank-staggered issue order** (`BANK_STAGGER`, default True: per-core walk rotated to start at `(first_tile // dram_banks) % core_tiles`, a host RT arg; False = byte-identical R2 schedule): write-only floor −12% (2522 → 2218), memcpy floor −7%. On the op (8–15 reps): c1 2810 → 2809 (flat), c4 2818 → 2720 (−3.5%), c2 31.35 → 30.73 us (−2%), all-zero 512² (d=512) 2610 → 2282 (−12.6%), all-keep 512² +2% (noise band). What binds c1 now: the fixed DRAM read-latency → write-latency round trip on the all-keep cores (≈ memcpy chain floor), not NoC occupancy or bank pressure. Next: a cost-weighted core assignment (keep/edge tiles cost a read plus a write, zero tiles a write only), so all-keep cores take fewer tiles. That is a work-distribution scheme change outside this heading's scope (barrier granularity / issue order), so it was not tried.

### [x] Refinement 4 — g6_triu answers every ttnn.triu call itself

**Type**: feature

**Goal**: `g6_triu` must take every call that `ttnn.triu` takes and return what `ttnn.triu` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.triu(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.triu` that its docstring (`help(ttnn.triu)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_triu_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.triu` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_triu` with the same result as `ttnn.triu`.
- `grep -n "ttnn\.triu(" ttnn/ttnn/operations/g6_triu/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.triu` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.

**Outcome**: every stock call form of the grid in `test_g6_triu_ttnn_calls.py` (360 cases) is answered by g6_triu's own single program and matches stock: dtypes bf16 / f32 / bf8b / bf4b / int32 / uint32, TILE any rank and shape, ROW_MAJOR tilized in-program (TILE output), DRAM / L1, interleaved / sharded, `memory_config`, zero volume (no program), stock's int32-wrap mask, and stock's error kinds. The refusal file has 0 rows. No native ttnn op call and no host upload. Device-ns A/B, medians of 11: all 25 forms run at 0.21–0.81x stock, and none ties or loses. Kept bits stay a torch.triu bit copy where stock canonicalizes NaN / -0.0 / subnormals. The golden suite is 23/23. The positional form `g6_triu(x, d)` (which stock refuses) keeps the Phase-0 contract the frozen golden suite pins. Remaining headroom: sharded inputs go through TensorAccessor rather than zero-copy shard-local blocks; that was not pursued here because it is a perf lever and every sharded form already beats stock 3–4x.
