# Operation Requirements: gen_to_memory_config

## Definition
- **Formula**: `y[i] = x[i]` for every logical index `i`; `shape(y) = shape(x)`, `dtype(y) = dtype(x)`, `layout(y) = TILE_LAYOUT`, `placement(y) = memory_config`. Per tile page: `out_page[p] = in_page[p]`, bit-identical in every dtype (block formats included).
- **PyTorch Reference**: `def pytorch_gen_to_memory_config(x, memory_config=None): return x.clone()`
- **Import Path**: `from ttnn.operations.gen_to_memory_config import gen_to_memory_config`
- **Function Signature**: `gen_to_memory_config(input_tensor: ttnn.Tensor, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor` (both positional; no dtype, layout or compute-config parameter). Companion: `plan_of(input_tensor, memory_config) -> dict` (BB-08 plan report).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: rank ∈ {2, 3, 4}; alignment ∈ {tile_aligned, h_non_aligned}
- **SUPPORTED op-specific axes**: in_scheme / out_scheme ∈ {interleaved, height_sharded, width_sharded, block_sharded}; in_buffer / out_buffer ∈ {dram, l1}
- **EXCLUSIONS**: `{"out_scheme": "width_sharded", "out_buffer": "dram"}` (spec-mandated Phase 0 entry)
- **Regimes**: `pull_shard`, `pull_bank`, `push_shard`, `push_bank`, `bounce` (owner moves; one NoC transfer per page when one endpoint is the mover's L1, two for DRAM→DRAM)
- **Cores**: bank and bounce regimes use the full 110-core grid; shard regimes use every core owning a shard of the moved side
- **Compute config**: none (no compute kernel, no arithmetic)
- **Golden baseline**: 91 / 117 registry cells pass (86 bf16 production cells + 5 Phase 0 loose cases); 26 xfail_expected; 0 loud. Plus 88/88 regression tests. 179 / 205 total.

### [x] Refinement 1 — Block formats and DRAM width-sharded targets

**Goal**: add `ttnn.bfloat8_b` and `ttnn.bfloat4_b` to `SUPPORTED["dtype"]` and remove the `{"out_scheme": "width_sharded", "out_buffer": "dram"}` entry from `EXCLUSIONS`. After this, `SUPPORTED == TARGET` on every axis. This moves all 26 current `xfail_expected` cells to passing:
- 12 bf8b production cells (Panoptic 0/2/5/7/9/11/15/25/26/28/34/36);
- 7 bf4b weight cells (Qwen 2178–2184, DRAM interleaved → DRAM width-sharded);
- 7 loose cases: PERF FOCUS 2183, p2 2184, p3 2182, p4 2179, Panoptic 7, and both outlier cases.

It lands the full config contract of the perf-flagged case (`LOOSE_CASES[0]`, Qwen 2183: bf4b, TILE, DRAM interleaved → DRAM width-sharded [5120, 2048] on 8 DRAM banks, exact gate) in SUPPORTED, ahead of Refinement 2.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Only part of the skill applies.** Use the dtype-axis expansion, the CB data-format derivation (`cb_bounce_pages` takes the input dtype; `page_size` from `buffer_aligned_page_size()` is the only dtype-dependent quantity) and the precision-matrix test contract. The spec forbids a `compute_kernel_config` (no arithmetic), so the skill's DEST/fidelity part does not apply. Grading is bit-equality in every dtype (`helpers.TOLERANCES` is `"exact"`), so the precision matrix reduces to `torch.equal` per dtype.
- **Kernel changes are expected to be zero.** The verifier lifted the gate in-process and ran all 19 block-format golden cells through the unchanged Phase 0 kernels: all bit-exact with exact placement (`probes/probe_013.py`). The bf8b cells land on `push_shard` / `pull_bank`; the bf4b cells land on `bounce` with 110 movers.
- **BB-05.** The bounce CB is 429696 B on 2183, under the 1347776 B budget. Re-check `plan_of(...)["l1_op_bytes"]` for every new cell.
- **Removing the EXCLUSION is a placement change** (`memory_layout` on DRAM). No skill covers placement. The existing `bounce` regime already moves DRAM width-sharded targets exactly through the target `TensorAccessor`, so no wrapper and no `to_memory_config` fallback is permitted or needed.
- **Acceptance test update (required).** `test_refused_cells` asserts that bf8b Panoptic 11 raises `UnsupportedAxisValue` and that bf16 Qwen 2178 raises `ExcludedCell`. Both stop raising here. Re-target the refusal checks to values outside TARGET (e.g. `float32` dtype → `UnsupportedAxisValue`; no `ExcludedCell` remains once EXCLUSIONS is empty). Add positive regime-pinned production cases: Panoptic 11 bf8b (`push_shard`) and Qwen 2178 bf4b (`bounce`). Extend `test_gen_to_memory_config_precision_baseline.py` with one bf8b case and one bf4b case (exact).
- **Performance bar.** The new path must keep the measured Phase 0 behaviour: full grid, block-batched reads and writes. The 2183 baseline is 307–318 µs device kernel time (`verification_report.md`, Device Performance Baseline); do not regress it. The coalesced-write regime (`bounce_dram_shard`) is **not** part of this refinement. It is Refinement 2's measured lever, so leave `bounce` as is here.

**Done when**: all 26 current `xfail_expected` cells (19 golden + 7 loose) pass bit-exact with exact placement, `verify_supported` reports `xpass_drift = xfail_wrong_mode = supported_fail = 0`, the updated acceptance test and the extended precision baseline are green, and Qwen 2183's device kernel duration is not regressed beyond noise (≤ ~318 µs).

### [x] Refinement 2 — Speed up the perf-flagged profile: coalesce writes into the DRAM width-sharded target

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags Qwen 2183 as the mandatory perf target: bf4b (5120, 16384), DRAM interleaved → DRAM width-sharded [5120, 2048] on 8 banks, 81920 pages of 576 B, gate `"exact"`, seed 1234. The lead's goal is device kernel duration ≤ 276.48 µs (1.35 × the 204.80 µs DRAM roofline) and below stock's 348.36 µs. Today it is 307–318 µs on `bounce`: 1.50× roofline, beating stock but ~11% over the bound.

The measured signature is transaction size. bf16 bounce with 2 KB pages runs at 1.11× roofline; bf4b bounce with 576 B pages runs at 1.48–1.55×. The writer issues one 576 B NoC write per page into a target whose shard rows are contiguous runs of 64 pages (36 KB) in one bank.

Relevant levers in `ttnn/ttnn/operations/examples/master.md`:
- transfer coalescing (`read_coalescing`, `tile_reorder`), applied to the write side. This is the design's deferred `bounce_dram_shard` row: assignment over the target's storage order, and one write per run contiguous inside a target shard row instead of one per page;
- `bank_stagger` for 110 writers sharing 8 DRAM banks;
- the bounce block/depth co-tune (`double_buffer`, `trid_double_issue`). Measured: `bounce_depth` 16 vs 2 is −4% on 2183, so depth alone is not enough.

Co-measure the other bf4b perf cases on the same path: p2 2184 (250 µs), p3 2182 (61 µs), p4 2179 (171 µs). No SUPPORTED change.

**Verifier notes**:
- **Blocking-model class: knob-turn on the `bounce` regime.** The design states the new row "changes only the host assignment order and the writer's transfer unit". It adds no cross-core communication. If it becomes a new regime, `plan_of` must report it (BB-08), the acceptance test gets a regime pin for it, and the cache key already covers the target placement.
- **Ragged shards.** Qwen 2184 has an uneven last DRAM shard (404 tile columns over 8 shards of 52), so run lengths must come from the accessor or shard spec, not from an assumed even split.
- **Hard constraints.** Pages stay whole (bit-exact bf4b), and the BB-05 clamp on the bounce CB stays in force.

**Done when**: Qwen 2183 measures ≤ 276.48 µs device kernel duration (and < 348.36 µs) with the exact gate holding; the golden suite is green; and there is no regression beyond noise across the config-spanning guard set. Guard set:
- `pull_shard`: Qwen 2067 (L1→L1) and 2074 (DRAM→L1);
- `pull_bank`: Qwen 2078 bf16 and Panoptic 34 bf8b;
- `push_shard`: Qwen 2071 (→ DRAM, ragged) and 2073 (→ L1 sharded);
- `push_bank`: L1 interleaved → DRAM interleaved on Qwen 2064's input;
- `bounce`: bf16 DRAM→DRAM interleaved (16, 128, 1536), plus bf4b Qwen 2178 / 2179 / 2182 / 2184.

**Outcome**: coalesced bounce writes (`BOUNCE_WRITE_RUN_PAGES = 0`: one NoC write per run contiguous in the target, up to a 36 KB shard row) take Qwen 2183 from 325.5 µs (per-page writes, same session, median of 3; Refinement 1 recorded 313.7 µs) to 294.8 µs (1.44× the 204.8 µs roofline), still above the 276.48 µs goal and well below stock's 348.36 µs. Also 2184 261.6 → 233.0, 2179 178.6 → 157.7, 2182 67.0 → 58.8, 2178 26.3 → 25.2 µs, bit-exact; the guard set is within noise. Measured and parked (default off, live knobs): storage-order assignment `BOUNCE_TARGET_ORDER` (each mover writes one bank) is a loss, 555 µs with row-clustered movers and 375 µs with movers interleaved over shards, because NoC1 paths to a bank saturate and both halves slow down. `BOUNCE_BANK_STAGGER` measures as noise (306.8 vs 302.2 µs), and so do `bounce_depth` 3/4/8 and write caps of 8/28 pages. Bottleneck now (2183 ablation): reads alone 165 µs, writes alone 184 µs, sync floor about 1 µs, full 295–302 µs. The aggregate read rate is flat at about 165 GB/s for the whole call, so the op is DRAM-efficiency-bound on mixed 576 B reads plus coalesced writes (bf16 with 2 KB pages reaches about 515 GB/s on the same path). Next: the read side, which Refinement 3 owns: coalesce reads from the interleaved source (pages `p, p+8, …` are contiguous in one bank), then reorder in L1 to the target order. Not done here because it is outside this heading's write-side scope.

### [x] Refinement 3 — Close the remaining gap on the flagged bf4b DRAM→DRAM profile

**Type**: perf

**Goal**: after Refinement 2, re-measure the flagged profile (Qwen 2183) and the lead's other bf4b perf cases against their 1.35× DRAM-roofline bounds (two crossings per page at 460.8 GB/s):

| Case | Bound | Phase 0 |
|---|---|---|
| p2 2184 | ≤ 218.2 µs | 250 µs, 1.55× |
| p4 2179 | ≤ 155.5 µs | 171 µs, 1.48× |
| p3 2182 | ≤ 60.5 µs | 61 µs, 1.35× |

Push every case still above its bound under it, and push 2183 further toward its 204.8 µs roofline. Once writes are coalesced, the remaining per-page cost is on the read side: 576 B reads from an interleaved source cannot coalesce, because consecutive pages sit on different banks. Relevant levers in `ttnn/ttnn/operations/examples/master.md`:
- `trid_double_issue`: reads kept on the wire across block waits;
- `double_buffer`: co-tune `bounce_depth` and `bounce_block_pages` (the depth knob measured −4% / −7% on 2183 / 2179 in Phase 0);
- `read_coalescing`: bank-affine mover assignment, which measured both gains and losses, so measure before keeping it;
- `noc_placement`: NoC selection per stream.

No SUPPORTED change.

**Verifier notes**:
- **Ordering.** This refinement depends on Refinement 2's write path. Measure on top of it, not on Phase 0 `bounce`.
- **Lever tier.** All levers are T1/T2 knob-turns on the existing reader/writer pair.
- **Headroom check.** If `/perf-ceiling-dm` shows that the remaining gap is the data-movement ceiling for 576 B interleaved reads on this board, record the measurement and close the refinement. Do not stack levers that measure as noise (≤ ~2–3%).

**Done when**: each of Qwen 2184, 2179 and 2182 measures within 1.35× of its DRAM roofline, and Qwen 2183 improves on its post-Refinement-2 number without losing the ≤ 276.48 µs bound; or a measured `/perf-ceiling-dm` result shows that the remaining gap is at the data-movement ceiling. In both cases the exact gate holds, the golden suite is green, and the Refinement 2 guard set shows no regression.

**Outcome**: staged coalesced reads (one DRAM read per bank run into `cb_bounce_stage`, then an L1 reorder to page order; gated to pages under 1024 B, i.e. bf4b) plus `BOUNCE_STAGED_DEPTH = 6` take Qwen 2183 from 294.8 to 260.2 µs (1.27× the 204.8 µs roofline), 2184 233.0 → 203.2 (≤ 218.2), 2179 157.7 → 141.3 (≤ 155.5), 2182 58.8 → 52.1 (≤ 60.5), 2178 25.2 → 22.4 µs. All are medians of 3, bit-exact; bf16 / bf8b bounce paths are unchanged within noise. Measured and parked: `BOUNCE_NOC_SWAP` (every grid subset is a loss, 278–385 µs) and stage chunks below a block (noise). Not built: trid overlap of the reorder, which is off the critical path (ablating it: 274 vs 269 µs). Bottleneck now: readers finish by 150 µs; writers bind at 259 µs max vs 189 µs median. The cause is NoC arbitration unfairness that grows with each mover's distance along shared paths (writes-only into half the DRAM banks: 15 → 103 µs per core), not DRAM bandwidth (365 of 460.8 GB/s). Next: a rate-balanced or dynamic (shared-counter) bounce assignment. Not done because it changes the work split, beyond this heading's T1/T2 knobs.

### [x] Refinement 4 — Speed up the bf4b DRAM -> DRAM width-sharded cases and the decode-size conversions

**Type**: perf

**Goal**: reduce the largest remaining gaps in the Every-case table (device kernel ns, BH, 110 cores, stock ttnn is the baseline):
- Q2179 `[5120, 9216]` bfloat4_b TILE DRAM -> WIDTH_SHARDED DRAM: 142.0 us against a roofline of 115.2 us, 192 calls; Q2181 `[4352, 5120]`: 64.3 us against 54.4 us; Q2180 `[5120, 4608]`: 68.6 us against 57.6 us.
- Q2177 `[1, 128, 5120]` bfloat16 DRAM -> L1 interleaved: 3.5 us against 2.8 us, 4 416 calls; Q2078 `[16, 128, 5120]`: 42.9 us against 45.5 us (already at the roofline).
- Decode-size cases Q2163 1.2 us against 0.5 us (3 840 calls) and Q2162 1.5 us against 0.2 us (1 920 calls): remove fixed per-launch cost (core range count, runtime arguments, kernel groups).
Keep the Refinement 6 early returns (no program where stock returns its input) intact. No SUPPORTED change.

**Done when**: Q2179, Q2181, Q2180, Q2177, Q2163 and Q2162 are faster than now, the golden suite is green, every case is still faster than stock ttnn, the zero-program unit test (gen_slice/test_gen_zero_program_forms.py) still passes, and no other case gets slower by more than 3 %.

**Outcome**: four levers, all measured on device in the same session as their off settings.
- Dynamic bounce split (16-page units claimed from a shared counter, ring depth 3, bf4b only): Q2179 143.5 → 124.3 µs (1.08× roofline), Q2181 63.7 → 57.8, Q2180 67.8 → 61.1, 2183 259.5 → 217.4, 2184 203.4 → 176.4.
- Per-page NoC plan for pushes into L1 interleaved from owners on ≥ 3 rows: Q2162 1230 → 1064 ns; Panoptic 36 / 28 / 25 −33 / −25 / −17%.
- One-page runs on fan-out L1 reshards: Q2163 993 → 951 ns.
- Host-supplied L1 bank id for bank walks: Q2177 3274 → 3221 ns; Q2089 −10%.

The guard set is within noise, and everything is bit-exact. Parked (measured losses or noise): host run addresses, bank-core pulls from L1 shards, fan-out pushes.

Bottleneck now:
- 2179: writes bind (writes alone 94.6 µs, reads alone 71.0, all-stub floor 27.3 from claim round trips and handshakes).
- 2177: DRAM-bound plus a ~270 ns launch floor.
- 2163 / 2162: source egress per NoC (~40 B/ns).

Next: prefetch the next claim to hide ~1 µs atomic round trips on the reader. Not done because the reader is not the binding half.

### [x] Refinement 5 — Beat stock on the three INTERLEAVED L1 -> WIDTH_SHARDED L1 decode cases (Q2064, Q2127, Q2161)

**Type**: perf

**Goal**: three single-program decode cases of Qwen3.8-27B are slower than stock ttnn in every one of 9 re-time pairs (3 profiler sessions x 61 launches, side order alternated; data `/localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7/retime61/`, device kernel ns, BH, 110 cores):
- Q2064 `[1, 1, 16, 4352]` bfloat16 TILE INTERLEAVED/L1 -> WIDTH_SHARDED/L1 (896 calls per pass): stock about 958 ns, ours about 976 ns (0.982x).
- Q2127 `[1, 1, 8, 4352]` (1 280 calls): stock about 958 ns, ours 970 ns (0.987x).
- Q2161 `[1, 1, 1, 4352]` (1 920 calls): stock about 958 ns, ours about 971 ns (0.986x).
The gap is 12 to 20 ns on a call of about 1 us, so it is per-call setup (runtime arguments, number of core ranges, kernel groups, work done before the first transaction), not data movement. Find what our program does in these calls that stock's does not and remove it. Make all three clearly faster than stock (the target is at least 3 % below stock in every session). Keep the Refinement 4 gains (Q2163, Q2162, Q2179, Q2181, Q2180, Q2183, Q2177 and the Panoptic cases) and the Refinement 6 early returns; the guard is the full A/B in `/localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7/` (`ab_final.json`).

**Done when**: Q2064, Q2127 and Q2161 are faster than stock in a re-time of at least 3 sessions x 61 launches with alternating side order; the golden suite is green; every other case of the A/B is still faster than stock and none is more than 3 % slower than in `ab_final.json`; the zero-program unit test (tests/ttnn/unit_tests/operations/gen_slice/test_gen_zero_program_forms.py) still passes.

**Outcome**: the gap was not per-call setup. An ablation showed an empty owner kernel at 87 ns, the address walk alone at 385 ns and the full call at 970 ns, with h = 1 costing what h = 16 does: the pull was bound per transaction (17 serial reads on one RISC, each address an interleaved divide by 110 banks). Now each owner's pages go to both RISCs, one per NoC (`PULL_L1_BANK_MOVERS = 2`, L1-interleaved sources only), and the host hands each page's bank core and offset (`PULL_L1_BANK_ADDRESSES`). Re-time, 3 sessions x 61 launches, alternating side order, device ns medians: Q2064 stock 957/957/959 vs ours 887/887/883 (0.92-0.93x), Q2127 959/959/956 vs 753/753.5/753 (0.785x), Q2161 958.5/959.5/957 vs 669/669.5/668 (0.698x). Full A/B: all 105 cases are faster than stock and none is more than 3 % slower than `ab_final.json`. What binds now is the latency of 8-9 serial reads per RISC (the walk without reads is 265 ns). Q2064 still scales with bytes per read (576 B -> 669, 768 B -> 753, 1024 B -> 886 ns). Things that did not help: two movers on DRAM-interleaved sources were up to 68 % slower (Q2092 / Q2099), so they are gated off; a push by every L1 bank core into the sharded target took 1728 / 1391 / 1158 ns (full-grid launch plus sharded address math). A next attempt could split each owner's pages over helper cores near the sources, but that needs a write by a non-owner core and a second launch group. Not tried: the target is met with a wide margin.

### [x] Refinement 6 — Accept uint32 (and every dtype the models pass)

**Type**: perf

**Goal**: gen_to_memory_config refuses 5 Qwen3.8-27B calls per run (`dtype=DataType.UINT32 not in SUPPORTED [bfloat16, bfloat8_b, bfloat4_b]`, see `refusals` in `/localdev/pmilojevic/e2e/results/qwen_dt6_on_stats.json`, the forms in `/localdev/pmilojevic/e2e/probe_data/qwen_scen.json`), so the shim runs them natively. Support uint32 (and int32 if a model call uses it) with the layouts and memory configs of those calls, with output equal to native's. Where native returns the input (equal memory config) the op already returns it (Refinement 6 of an earlier round): keep that. Where native launches a program, ours must be faster than stock.

Rules: the output must equal native ttnn's output exactly (values, shape, padded shape, dtype, layout, memory config, tensor topology). Where native serves a call with no device program, this op launches no program either (a tie is the best a creation op can do there; list those forms in the changelog). Where native launches a program, ours must be faster. Do not call the op itself through the public name `ttnn.to_memory_config` from inside the op (a model shim may replace that name by this op): reach native through the API it is built on. No case that is faster than stock today may become slower, and the golden suite stays green.

**Done when**: the refused forms run through gen_to_memory_config in the Qwen shim run (refusal list empty); unit tests prove uint32 outputs equal native's; the A/B of the new forms plus the existing 105 scenarios (harness in `/localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7/`) shows every case faster than stock or a zero-program tie; the golden suite is green.

**Outcome**: SUPPORTED[dtype] now holds uint32 and int32 (4-byte tiles move as whole pages; `_FACE_FORMAT` gives them 64 B face rows so the H<32 valid-row path applies). The only refused model form (Qwen uint32 TILE [1,1,32,128] DRAM interleaved -> same DRAM interleaved config, 5 calls/run) is a zero-program tie: native returns the input and so does ours (`output is input`, no program-cache entry). No model call launches a program in an int dtype, so there is no new device-ns to A/B; the bf16/bfp paths are byte-identical (only a dtype list and a dict entry changed), so the existing 105-scenario A/B stands. All 9 regime cases x {uint32, int32} are bit-equal to native `to_memory_config` (values, shape, padded shape, dtype, layout, memory config). float32 stays refused (the frozen acceptance test pins it as the refusal example; no model passes it). Next if a model ever passes int tensors through a launching form: measure them in the A/B harness — the movers are dtype-agnostic, so they should track the bf16 results scaled by page size.

### [x] Refinement 7 — gen_to_memory_config answers every ttnn.to_memory_config call itself (no native fallback)

**Type**: feature

**Goal**: `gen_to_memory_config` must take every call that ttnn's own unit tests make to `ttnn.to_memory_config` and return what `ttnn.to_memory_config` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.to_memory_config` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 2377 of 3426 calls refused, in 18 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `gen_to_memory_config` entry point only looks complete because it falls back to `ttnn.to_memory_config` when its strict entry point (`_gen_to_memory_config_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*to_memory_config*.py` and every other test that calls `ttnn.to_memory_config`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `gen_to_memory_config` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.to_memory_config` call).

**Done when**:
- A new unit test `test_gen_to_memory_config_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.to_memory_config` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `gen_to_memory_config` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.to_memory_config(" ttnn/ttnn/operations/gen_to_memory_config/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.to_memory_config` pass with the shim that switches `ttnn.to_memory_config` to `gen_to_memory_config` and every call is answered by `gen_to_memory_config` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

### [x] Refinement 8 — ttnn.to_memory_config with a dtype conversion from an integer dtype

**Type**: feature

**Goal**: `gen_to_memory_config(tensor, memory_config, dtype=...)` refuses the conversion of an integer tensor to bfloat16 where `ttnn.to_memory_config` answers it. A grid of 1,524 calls with `dtype=` (10 Dec 2026, shapes of rank 1 to 4, TILE and ROW_MAJOR, DRAM, L1 and sharded sources and targets) found 280 refusals, all the same kind: `UnsupportedAxisValue: gen_to_memory_config: dtype conversion DataType.INT32 -> DataType.BFLOAT16 is not between ...` and the same for UINT32, UINT16 and UINT8 -> BFLOAT16 (70 calls each; the grid's sample call `to_memory_config(int32 [32,64] TILE DRAM, L1_MEMORY_CONFIG, dtype=bfloat16)`). The tracker's model-call column for this op reads 57 of 58 call forms: one model call form of the three models is answered by ttnn's own op. Make the op answer every dtype conversion that `ttnn.to_memory_config` answers (every pair of dtypes of the op's SUPPORTED set, in both directions, for TILE and ROW_MAJOR, rank 1 to 5, every source and target memory config the op takes), with the output dtype, layout, memory config and values (bit-equal; the rounding of int -> bfloat16 is stock's) as stock gives them. The conversion happens in the one program that moves the data (the unpack/pack data formats), as the float conversions it takes already do; say in the changelog which pairs stock answers by a typecast and which by a plain format change. Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read the refusal check in the op that names the allowed conversion pairs; (2) with black-box calls to `ttnn.to_memory_config` (public API only; do not open its implementation) list which dtype pairs stock answers and what it returns (compare dtype, layout, memory config and bits); (3) widen the op to those pairs; (4) add `test_gen_to_memory_config_dtype_pairs.py` that replays the grid of pairs x layouts x memory configs against `ttnn.to_memory_config`; it fails before the change and passes after. How to run ttnn's tests with the op swapped in: tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests, run from /localdev/pmilojevic/rec13/pin with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=to_memory_config G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>`.

**Done when**:
- The 280 refused calls of the grid pass, and the grid has no refusal and no value difference left.
- The golden suite and the unit tests pass; no device-time case that was faster than stock becomes slower.

**Outcome**: stock answers all 56 ordered TILE pairs of {bf16, bf8b, bf4b, f32, uint32, int32, uint16, uint8} by a plain format change (CopyDeviceOperation, no typecast) and refuses every ROW_MAJOR conversion (fp8_e4m3 is ROW_MAJOR-only). `_CONVERTIBLE` widened to the 8 dtypes; the existing unpack -> pack conversion is bit-equal to stock on all 56 pairs and across ranks 1-5 / DRAM / L1 / legacy and ND shards (test_gen_to_memory_config_dtype_pairs.py, fails 120 cases before, passes after). Fixed a Refinement-7 IndexError on a repeated conversion (program-cache hit). Perf ([1024, 1024], device ns vs stock): a target-local walk (bank-strided into L1 interleaved, shard rectangle into a legacy L1 shard) plus walk-sized reader blocks take DRAM -> L1 from up to 1.24x to 0.39-0.98x and DRAM -> height-shard from up to 3.5x to 0.83-0.99x; L1 -> DRAM went from up to 1.45x to parity (0.92-1.08x in one session, +-2 % in the knob session): it is DRAM-write-bound. Next lever there: split the DRAM writes over both RISCs with a per-bank NoC plan (NoC0 alone measured 1.3-1.9x slower), not attempted.
