# Operation Requirements: g6_sharded_to_interleaved

## Definition
- **Formula**: `out[i] = input_tensor[i]` for every logical index `i`, bit for bit. Page `p = a*C + b` of the interleaved output holds the input tile at tile row `a`, tile column `b`.
- **PyTorch Reference**: `def ref(x, memory_config=None): return torch.clone(x)`
- **Import Path**: `from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved`
- **Function Signature**: `g6_sharded_to_interleaved(input_tensor: ttnn.Tensor, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor` (both positional; input TILE, height- or width-sharded in L1, rank 2 or 4; `memory_config` interleaved DRAM or L1; output has the input's shape and dtype, TILE, interleaved as `memory_config` names)

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED op-specific axes**: in_scheme ∈ {width_sharded}, buffer ∈ {dram}
- **Regime**: `owner_writes`. Each shard core writes its resident shard (zero-copy `cb_input_shard`) straight to the interleaved pages: one NoC crossing per tile, one barrier per kernel.
- **Cores**: the input's shard grid (32 cores for p2, 103 for p1). Placement fixes the assignment; this is the minimum-traffic split.
- **Knobs**: `Knobs.blocks_per_shard = 1`, `Knobs.writer_lanes = 1` (single source, part of the cache key).
- **Compute config**: none (no compute kernel, no arithmetic)
- **Golden baseline**: 13 / 17 cells passing (13 supported_pass, 4 xfail_expected, 0 loud), per `verifier_report.json`

### [x] Refinement 1 — Claim the Panoptic production contract: bfloat8_b, height_sharded, L1 output

**Goal**: add `ttnn.bfloat8_b` to `SUPPORTED["dtype"]`, `"height_sharded"` to `SUPPORTED["in_scheme"]` and `"l1"` to `SUPPORTED["buffer"]`, so that SUPPORTED == TARGET. This lands the full contract of the perf-flagged `LOOSE_CASES[0]`: (1,128,256,32) bf8b, height (320,32) on two ranges, written to L1 interleaved. All three are **knob-turns** of the one owner-writes block operation:
- the dtype only changes the page size (1088 B bf8b pages, shared exponents moved verbatim as raw bytes, never through unpack/pack);
- the scheme only changes host-computed RT args (shard rectangle origin);
- the buffer only changes `TensorAccessorArgs(output)`.

EXCLUSIONS stays `[]`. The prompt forbids gating any production cell, and no size/shape tagger may be added. No `compute_kernel_config` is exposed: the op has no compute kernel, and the contract fixes the two-argument signature.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- The verifier already ran p1 production and p1 other spec through the real entry point with SUPPORTED widened, and both are bit-exact (verification_report.md § Precision Baseline). This refinement should therefore need zero kernel or descriptor changes; any kernel change here is a red flag.
- `in_scheme` / `buffer` are memory-placement values with no dedicated skill. The native path is already the zero-copy sharded-CB placement (`cb_descriptor_from_sharded_tensor`) and must stay so: never re-read the local shard through a TensorAccessor.
- Remove the `monkeypatch` SUPPORTED widening from `test_..._precision_baseline.py` and `test_..._perf.py` once claimed (it becomes a no-op; delete it for clarity).
- Run only the cells this change can affect (BB-22): the four xfail_expected cells plus the acceptance file.

**Done when**:
- the four current `xfail_expected` cells pass bit-exact: golden 17/17 supported_pass, 0 loud categories;
- the acceptance file shows 8 passed, 0 xfailed;
- the precision baseline stays bit-exact on all four cases.

### [x] Refinement 2 — Speed up the perf-flagged profile: kernel-side write issue

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags p1 as the mandatory perf target: (1,128,256,32) bfloat8_b, height sharded (320,32) on (0,0)-(10,8)+(0,9)-(3,9), row-major, written to L1 interleaved. Its perf goal is a kernel time below the 2.05 µs stock incumbent, and its gate is exact.

Phase 0 measures 1939 ns kernel and 5954–5960 ns/op trace replay. Speed up the kernel's write-issue phase on this exact config using the relevant `ttnn/ttnn/operations/examples/master.md` levers:
- `split_reader`: the existing `Knobs.writer_lanes=2`, measured at 1564.5 ns kernel but +210 ns replay.
- `bank_stagger`: rotate each core's start row so neighbouring cores do not hit the same L1 banks at once. Use a host-derived per-core start index, not a per-row modulo.
- `noc_placement`: choose the NoC per lane or per core.

These are T2 knob-turns on the surface the planner exposed, so several can be tried in one phase. No SUPPORTED change.

**Verifier notes**:
- Depends on Refinement 1: the flagged config must be claimed, not measured through a widened SUPPORTED.
- The model replays traces, so a lever counts only if it does not regress replay ns/op. The second-lane result above (kernel −19%, replay +3.5%) shows the two measures can disagree. If a lever wins kernel but loses replay, it may be gated by a host predicate, but the plan must stay reportable via `last_plan()` (BB-08) and in the cache key (BB-07).
- Use `test_g6_sharded_to_interleaved_perf.py` (kernel ns under `--profile` + `probes/perf_csv_summary.py`; replay via `test_trace_replay_ns_per_op`).

**Done when**:
- measured DEVICE KERNEL DURATION on the flagged p1 config improves over 1939 ns with replay ns/op not above ~5960;
- the gate stays exact and the golden suite is green;
- there is no regression across the guard set: one representative per kernel path × placement, i.e. p2 width bf16 → DRAM (1429.5 ns kernel / 2820 ns replay) and p2 → L1.
**Outcome**: p1 kernel 1939 → **1299 ns** (−33%), replay 5952–5960 → **5883–5887 ns/op**; gate exact, golden 17/17. Bottleneck was NoC congestion, not RISC issue cost: on one lane the 10-write issue zone took 1198 cycles p50 (2215 max) against 292 uncontended, and at every step the 103 cores hit only 11 of the 110 L1 banks. Winning plan (gated by `select_knobs`: L1 output with ≥ `L1_OUTPUT_MIN_PAGES`=512 pages) = one BRISC kernel in DM_DYNAMIC_NOC that alternates writes over NoC0/NoC1 (`dual_noc`), plus a host-derived start slot `(first_page // num_banks) % lane_slots` (`bank_stagger`). Neither wins alone (stagger 2067, dual 1710); together they reach 1297, beating the second-lane variants (lanes2 1570, lanes2+stagger 1390) without the second kernel's replay cost. NoC0 for the single lane loses (2397). Guards unchanged: p2 → DRAM keeps the Phase 0 plan (dual/NoC0 hurt DRAM writes), and p2 → L1 (160 pages) keeps it too (dual was a flat kernel and +1.5% replay). Now: per-core end spread is tight (max 1821 cycles vs 2812), and issue is ~98 cycles/write evenly across the grid (aggregate L1-bank/NoC throughput) plus ~230 cycles of launch skew. Next would be per-call dispatch cost (Refinement 3, which dominates replay at ~3× kernel). Not tried here because it is out of this heading's scope.

### [x] Refinement 3 — Speed up the perf-flagged profile: per-call dispatch / launch cost

**Type**: perf

**Goal**: same flagged p1 config as Refinement 2. On it, the traced per-op cost (≈ 5960 ns/op) is about 3× the kernel (≈ 1939 ns) and ≈ 2× the FW duration (≈ 2874 ns), while p2 on 32 cores replays at ≈ 2820 ns/op. The gap is per-call dispatch/launch work, which scales with the 103 cores.

Reduce it on this exact config:
- shrink the per-core **unique** runtime args. Today each core gets 6 (`num_blocks, block_rows, block_cols, total_rows, first_page, src_first_slot`), most of which are uniform across a scheme and can move to common RT args / CT args, leaving only the shard index or first page per core;
- keep kernel core ranges to the shard grid's few rectangles (BB-17);
- keep the kernel binary small (BB-18).

Cross-check against the catalog in `ttnn/ttnn/operations/examples/master.md` for any applicable entry. No SUPPORTED change.

**Verifier notes**:
- Run after Refinement 2: its lane/NoC choice decides how many kernel instances (and RT-arg sets) exist, which is what this refinement trims.
- The program-cache contract must hold: only the output address may be patched per call, and orientation / range order must stay in `custom_program_hash` (the `cache_order` regression).

**Done when**:
- trace-replay ns/op on the flagged p1 config improves measurably over the Refinement 2 result, with no kernel-ns regression;
- the gate stays exact and the golden suite is green;
- there is no regression on the guard set (p2 → DRAM, p2 → L1) in kernel ns or replay ns/op.

**Outcome**: p1 replay **5886 → 2594–2601 ns/op** (−56%); kernel 1306 → 1285.5 ns (no regression), FW 2267 → 2253.5 ns. Guards: p2 → DRAM replay 2860 → 2102–2108 ns/op (kernel 1464.5 → 1455), p2 → L1 2816–2859 → 1624–1631 ns/op (kernel 994.5 → 991). Gate exact, golden 17/17. Lever: new knob `Knobs.derive_core_args`, on in every auto plan. The kernel gets **zero** per-core RT args (was 7). Each core finds its shard index from `get_absolute_logical_x/y()` and the shard grid's ranges, which go as common RT args and are cached with the build. It then derives its rectangle (ragged last shard clamped), first page, stagger slot and block split on device. The host checks that the coordinate → shard formula reproduces `corerange_to_cores` order and falls back to per-core args otherwise, and also for `writer_lanes=2`. Only the output address is patched per call; grid and orientation stay in the cache key and hash. The per-core unique-RT-arg writes were the dominant per-call dispatch cost: one write per core. Now replay ≈ FW duration + ~350 ns, so what remains is the kernel itself plus launch skew and the FW launch/teardown of 103 cores (FW − kernel ≈ 970 ns on p1). Next would be shrinking the remaining per-core launch (CB config and launch message are already multicast per range) or the DM_DYNAMIC_NOC fixed cost. Neither was tried here: they are outside this heading's RT-arg scope, and the replay floor now tracks FW duration.

### [x] Refinement 4 — g6_sharded_to_interleaved answers every ttnn.sharded_to_interleaved call itself (no native fallback)

**Type**: feature

**Goal**: `g6_sharded_to_interleaved` must take every call that ttnn's own unit tests make to `ttnn.sharded_to_interleaved` and return what `ttnn.sharded_to_interleaved` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.sharded_to_interleaved` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 47 of 51 calls refused, in 3 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `g6_sharded_to_interleaved` entry point only looks complete because it falls back to `ttnn.sharded_to_interleaved` when its strict entry point (`_g6_sharded_to_interleaved_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*sharded_to_interleaved*.py` and every other test that calls `ttnn.sharded_to_interleaved`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `g6_sharded_to_interleaved` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.sharded_to_interleaved` call).

**Done when**:
- A new unit test `test_g6_sharded_to_interleaved_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.sharded_to_interleaved` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `g6_sharded_to_interleaved` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.sharded_to_interleaved(" ttnn/ttnn/operations/g6_sharded_to_interleaved/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.sharded_to_interleaved` pass with the shim that switches `ttnn.sharded_to_interleaved` to `g6_sharded_to_interleaved` and every call is answered by `g6_sharded_to_interleaved` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**:
- The fallback is gone. The ttnn call forms (ROW_MAJOR, FLOAT32, BLOCK_SHARDED, `output_dtype`, `memory_config` omitted or keyword) are answered bit-exactly by one owner-writes program, with an added convert compute kernel only when `output_dtype` differs.
- ttnn's own s2i tests through the shim: 82 passed, 0 refusals. Unit dir and golden suite (6 cells + 15 loose/regression) green.
- Production kernels are unchanged (p1 1279.5 ns vs native 2019.5; p2 1453 vs 1496.5; p2 → L1 988.5 vs 1009) and replay matches Refinement 3.
- New RM paths are about 2× faster than native via the two-lane derived plan. TILE fp32, block and height forms tie with native; no case loses.
- Next would be a second lane for the bandwidth-bound TILE fp32 / block DRAM forms. Not tried because they already tie native, and the RM measurements show a lane only pays where the per-write issue cost binds.
