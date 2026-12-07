# Operation Requirements: g6_tril

## Definition
- **Formula**: `y[0,0,i,j] = x[0,0,i,j] if j - i <= d else +0.0` (a selection: kept elements bit-exact, dropped elements `0x0000`)
- **PyTorch Reference**: `torch.tril(x, diagonal)` (select form: `torch.where((j - i) <= d, x, 0)`)
- **Import Path**: `from ttnn.operations.g6_tril import g6_tril`
- **Function Signature**: `g6_tril(input_tensor: ttnn.Tensor, diagonal: int = 0) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape**: TARGET == SUPPORTED (`feature_spec.py` TARGET and Phase 0 both hold dtype `[bfloat16]`, layout `[TILE]`, alignment `["tile_aligned"]`), so there are **no generality refinements**. With generality exhausted, every slot is perf. `LOOSE_CASES[0]` (c1, `(1,1,512,512)`, `d = 0`, bfloat16, TILE, DRAM interleaved, exact gate) is the `attention: PERF FOCUS` case, so every perf refinement targets it. That config is fully supported today, so nothing needs to be unlocked first.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only
- **SUPPORTED op-specific axes**: none (`diagonal` is not an axis; every int takes the same path)
- **Cores**: full grid (110 on Blackhole), class-list split (nonzero and zero lists each ±1 balanced)
- **Regime**: store_route (reader masks partial tiles in L1, writer streams zero tiles from one resident page); no compute kernel
- **Golden baseline**: 14 / 14 passing (12 supported_pass + 2 regression tests; 0 loud)
- **Device baseline**: c1 ≈ 4.1 µs, c4 ≈ 4.1 µs, c2 ≈ 34.2 µs

### [x] Refinement 1 — Shorten c1's per-core latency chain (placement, zero source, bank order)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags c1 (`(1,1,512,512)`, `d = 0`, bfloat16 TILE DRAM-interleaved, gate `exact`) as the mandatory perf target. The lead's goal is ≤ 1.35× the hardware bound. The bound is ≈ 1.6 µs at Blackhole's nominal 512 GB/s for 802,816 B; confirm it with `/perf-ceiling-dm`. The goal is therefore ≈ 2.1 µs, against ≈ 4.1 µs measured today.

The verifier's probe ruled out grid occupancy: fewer cores is strictly slower (110 → 4.0 µs, 64 → 5.6, 32 → 5.9, 16 → 8.0), so keep `MIN_TILES_PER_CORE = 1`. Each core does about 1.2 reads and 2.3 writes, so the time is a per-core latency chain: launch → `prepare_zero_tile` self-write + barrier → zero writes, and in parallel the read round trip → mask → push → nonzero write → final write barrier.

First add per-RISC zones to find which RISC ends last. Then try the cheap levers from `ttnn/ttnn/operations/examples/master.md`:
- core placement order: row vs diagonal on Blackhole's asymmetric grid (`noc_placement`);
- per-core start rotation over DRAM banks (`bank_stagger`); every core's tiny range starts at an arbitrary rank;
- a zero-tile source that does not put a local zero fill + barrier ahead of the first DRAM write.

Several T1/T2 knobs belong in this one phase. No SUPPORTED change.

**Verifier notes**: these are knob and placement levers. Each must stay a single-source parameter in the plan or a CT switch, so it can be flipped per shape. The design's descriptor-cache key is the plan: any new knob belongs in `G6TrilPlan`, and `d` must stay a runtime arg (rule 4). Do not trade away rule 1 (never read a zero tile) or bit-exactness for speed.

**Done when**: device-ns on c1 improves beyond noise (> 3%) and moves toward the ≈ 2.1 µs goal. The c1 golden cells stay bit-exact, the full golden suite is green, and there is no regression across the guard set. The guard set is c4 (`d = −1`), c2 (`2048²`, many tiles per core), and c3 is correctness-only (< 32 tiles, per `perf_rules.txt`). It is one representative per tile-count regime on the single kernel path × TILE × DRAM-interleaved placement.

**Outcome**: c1 4.07 → 2.62 µs device kernel time (median of 15 calls; −36%, 1.56×); c4 4.18 → 2.64 µs; c2 34.3 → 34.2 µs (neutral). Bit-exact; golden 14/14. Per-RISC zones showed the critical link was the reader's RISC-store mask of the cut (diagonal) tile: ~2.0 µs per tile, while the writer just waited on it. Three levers won and are on by default. (1) The mask zeroes whole-zero faces with one NoC write from `MEM_ZEROS_BASE` and stores only the partial faces, by word column through a fall-through switch (2.0 → ~0.7 µs per tile). (2) `NZ_REVERSE_CORES` splits the nonzero list in reverse core order, so the ±1 extras of the two class lists land on disjoint cores (−8%). (3) The face NoC zero is a CT switch, and switching it off costs 14%. Three levers are measured but parked at byte-identical defaults as live plan knobs. `ZERO_SOURCE="mem_zeros"` (no fill + barrier) lost 3–5%: zero writes start ~200 ns earlier and contend with the critical reads. `CORE_PLACEMENT="diagonal"` lost 3–9% with the zero page and tied with mem_zeros. `BANK_STAGGER` lost 5%. The bottleneck now: on a cut-tile core the chain is a DRAM-contended read (~0.9–1.1 µs, against ~0.4 µs uncontended, because the zero writes share the bandwidth), then the ~0.7 µs face mask, then a ~0.35 µs write and barrier. Next lever: Refinement 2's split of the mask (and/or the zero writes) across both DM RISCs. Running the two partial faces in parallel on NCRISC and BRISC would cut ~0.3 µs, and moving zero writes behind the reader's barrier would cut the read contention. Not done here because it is a cross-RISC restructure, which is Refinement 2's scope.

### [x] Refinement 2 — Rebalance c1's work across the two data-movement RISCs and retire reads per tile

**Type**: perf

**Goal**: continue on the same flagged c1 shape and goal (≈ 2.1 µs, ≤ 1.35× the DRAM bound), using what Refinement 1's zones showed about the critical RISC. Two kernel-level levers in `ttnn/ttnn/operations/examples/master.md` match this op's profile, where the writer issues about 2× the reader's transactions:

- `split_reader`: move the core's zero-tile writes, or part of them, onto the reader RISC after its reads. Keep reads on NoC0 and writes on NoC1, or measure the alternative.
- `trid_double_issue`: give each read its own transaction id, so the first nonzero tile is masked, pushed and written as soon as it lands instead of after the whole block's barrier. Keep the CB ring-wrap invariant, which means nominal `block_tiles` reserve and push, or redesign it consciously.

This is one T2-heavy kernel-restructure phase. No SUPPORTED change.

**Verifier notes**: depends on Refinement 1's zones and measured result. If Refinement 1 already brings c1 within 1.35× of the confirmed bound, close this as `[x]`, record the measurement showing no remaining headroom, and make no kernel change. Moving zero writes onto the reader must keep BB-03: every NoC transaction the reader issues must be barriered before it returns. The writer's `cb_input_tiles` wait/pop pairing must stay symmetric with the reader's pushes on a core with `nz_count = 0`.

**Done when**: device-ns on c1 improves beyond noise over Refinement 1's result. The c1 golden cells stay bit-exact, the golden suite is green, and there is no regression on the guard set (c4, c2; c3 correctness only). Otherwise, it is closed with the measured no-headroom evidence described in Verifier notes.

**Outcome**: all three levers were built as single-source `G6TrilPlan` knobs (CT switches), are bit-exact under every combination, and were measured (median of 25 calls, Tracy device kernel ns). `READER_ZERO_PCT = 50` is on by default: the reader writes the tail of each core's zero range from its own zero page, after its first read barrier. On c2 that takes 34.4 → 29.5 µs (−14%; BRISC 34.4 µs / NCRISC 19.0 µs becomes 29.4 / 28.8, balanced). c1 2.57 → 2.56 µs and c4 2.61 → 2.59 µs are neutral, within noise. `MASK_SPLIT` (partial faces masked on both RISCs, zero faces written straight from `MEM_ZEROS_BASE`, block pushed on landing) and `READ_TRID` (per-tile trid retire and push, nominal block total kept) are parked off. On c1, alone or combined, they measured 2.52–2.56 µs against 2.57, which is noise, and they cost c2 about 1%. c1 did not improve beyond noise, because its bottleneck is DRAM bank 0, not either RISC. Ablation (c1, µs): empty kernels 0.18; reads only 1.28; reads plus nonzero writes without mask or zeros 2.05; everything except the mask 2.49; full 2.57. The mask is about 0.08 µs, no longer the critical link. The 8 Blackhole DRAM banks are not evenly loaded: page → bank = tj mod 8. Bank 0 carries 24 of the 136 reads and 32 writes, 115 KB, against the 100 KB average. So c1's real per-bank bound is ≈ 1.8 µs of transfer plus the 0.18 µs launch floor ≈ 2.0 µs, not the 1.6 µs even-spread figure. The remaining ~0.5 µs is bank-0 idle time: the read latency at the start, and the read → write turn-around at the end. Next: a bank-aware schedule. Issue bank-0 reads first, and hold the zero writes that land on bank 0 until after the reads, so they fill the read → write gap. Not done here: that is a global, per-bank issue-order scheme rather than a cross-RISC rebalance, and it is out of this heading's scope.

### [ ] Refinement W1 — g6_tril answers every ttnn.tril call itself

**Type**: feature

**Goal**: `g6_tril` must take every call that `ttnn.tril` takes and return what `ttnn.tril` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.tril(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.tril` that its docstring (`help(ttnn.tril)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_tril_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.tril` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_tril` with the same result as `ttnn.tril`.
- `grep -n "ttnn\.tril(" ttnn/ttnn/operations/g6_tril/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.tril` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.
