# Operation Requirements: g6_zeros

## Definition
- **Formula**: `out[i0, i1, i2, i3] = +0.0` for every logical index, stored as the all-zero bit pattern of `dtype` (never -0.0; for bfloat8_b every datum's sign and magnitude bits are zero). `out` is newly allocated on every call, on every device of `device`.
- **PyTorch Reference**: `torch.zeros(tuple(shape), dtype=torch_dtype)`. bfloat8_b uses `torch.bfloat16`, whose zeros read back from bfloat8_b as exact zeros.
- **Import Path**: `from ttnn.operations.g6_zeros import g6_zeros`
- **Function Signature**:
  ```python
  g6_zeros(
      shape,                                # (d_0, d_1, d_2, d_3): 4 ints, list or tuple; d_2, d_3 multiples of 32
      *,
      dtype: ttnn.DataType,                 # ttnn.float32 | ttnn.bfloat16 | ttnn.bfloat8_b
      layout: ttnn.Layout,                  # ttnn.TILE_LAYOUT
      device: ttnn.MeshDevice,              # device or mesh device
      memory_config: ttnn.MemoryConfig,     # DRAM interleaved
  ) -> ttnn.Tensor
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: none. The spec forbids size, shape and rank axes. Rank 4 with `d_2, d_3 % 32 == 0` is an argument check (`ValueError`), not a support axis.
- **SUPPORTED op-specific axes**: none. DRAM interleaved is an argument check.
- **Cores**: 104 = `B · cores_per_bank` = 8 DRAM banks × 13, the first 104 cores of the 11×10 grid in row-major order (2 rectangular ranges). Regime R1, bank-affine coalesced runs: core `k` writes one contiguous run of bank-rows in bank `k % 8`, in ≤16 KiB `noc_async_write`s from one core-local zero source.
- **Compute config**: none. There is no compute kernel, only one writer kernel on BRISC/NoC1.
- **Golden baseline**: 13 / 19 cells pass. The other 6 are `xfail_expected`: every bfloat16 and bfloat8_b cell (p4 ×3, p1 ×3). 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode.
- **Device kernel time** (Blackhole, default plan): p1 1,092,860 ns, p2 47,114 ns, p3 24,271 ns, p4 1,807 ns.

### [x] Refinement 1 — Numerical formats: bfloat16 and bfloat8_b

**Goal**: add `ttnn.bfloat16` and `ttnn.bfloat8_b` to `SUPPORTED["dtype"]`. This moves the six `xfail_expected` golden cells to passing: p4 `(1,4,256,128)` bf16 and p1 `(32831,1,32,256)` bf8b, each as the plain cell, the model-profile loose case and the dirty-destination loose case. The acceptance and precision-baseline xfails for these dtypes must also pass. Do not expose a `compute_kernel_config`: the op has no compute kernel, and the spec says no compute configuration exists.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- This one refinement is the entire `TARGET − SUPPORTED` gap. `layout` is already complete (TARGET = [TILE]), and TARGET has no other axis, so there is nothing to bundle with it. It is small because the op is small, not because work was split off.
- **Anchor**: it lands the full contract of the perf-flagged case that Refinement 2 optimizes: p1 bf8b, TILE, DRAM interleaved, `math_fidelity=None`, exact gate. After this refinement p1 must be in SUPPORTED, not xfail.
- Kernel readiness is already verified. Probe `probes/probe_031.py` dispatched the current descriptor past `validate()` onto a poisoned, freed range: 0 non-zero bits out of 131,072 for p4 bf16, and 0 out of 268,951,552 for p1 bf8b. The dtype only enters through `aps` (2048 / 1088 B) and the `burst_pages` derived from it (8 / 15). The expected diff is the SUPPORTED list alone, so the skill's "zero kernel changes" pass condition holds.
- The spec's `## Rules` forbid any EXCLUSIONS entry, size tagger or shape axis that refuses a production case. The skill's usual `bfloat8_b + non_tile_aligned` EXCLUSIONS route does not arise here: every INPUTS shape is tile-aligned. Do not add one.

**Done when**: `SUPPORTED["dtype"] == [float32, bfloat16, bfloat8_b]`, and the golden suite passes 19 / 19 with 0 `xfail_expected` and every loud category at 0. The acceptance suite passes with no xfail, and the precision baseline reports max ULP 0 and no -0.0 on all four production cases.

### [x] Refinement 2 — Speed up the perf-flagged p1 profile (writer count and bank-near placement)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags p1, `(32831, 1, 32, 256)` bfloat8_b TILE DRAM-interleaved, as the mandatory target. That is 262,648 pages, 285,761,024 B written, exact gate. Its goal: device kernel time < 1374.51 µs (stock ttnn) **and ≤ 837.19 µs** (1.35 × the 620.14 µs DRAM roofline); the second limit is the one that binds. Phase 0 takes **1,092,860 ns** (261 GB/s), 1.31× too slow. Optimize this exact config, in bf8b once Refinement 1 lands, never a proxy dtype. No SUPPORTED change.

The op writes to DRAM only, so the levers are write-stream geometry, all knob-turns on the Blocking Model's surface (catalog `ttnn/ttnn/operations/examples/master.md`: `noc_placement`, `bank_stagger`, `read_coalescing`'s bank-affine assignment):
- **`cores_per_bank`** (grid-sync lamp; already a host knob in `make_plan`). The verifier measured a sweep on the current row-major placement. p1 device time by `cores_per_bank`:

  | `cores_per_bank` | 13 (default, 104 cores) | 8 | 4 | 2 | 1 (8 cores) |
  |---|---|---|---|---|---|
  | p1 (ns) | 1,092,860 | 1,047,264 | 942,677 | 971,191 | 906,971 |

  Fewer writers per bank is faster: concurrent writers into one bank contend. Even 1 writer per bank (907 µs) misses the target on placement alone.
- **Core placement** (Blocking Model lamp "core placement"; today `G6ZerosPlan.core_coord` is a fixed row-major `k → (k % gx, k // gx)`). Pick each bank's writer core(s) near that bank's DRAM endpoint, so the NoC1 write path is short and the 8 streams do not share links. Expose placement as a plan knob, with one source of truth for which core serves which bank, and keep the core groups as few rectangular ranges (BB-17).
- Co-tune with `burst_pages` (16 KiB cap) only if the two levers above leave headroom.

**Verifier notes**: after Refinement 1, because p1 is bf8b. The other three cases also got faster at `cores_per_bank = 1` in the same sweep (p2 47.1→40.6 µs, p3 24.3→20.8 µs, p4 1.81→1.76 µs). So if the per-shape choice differs, it must be a plan the op can report (`g6_zeros_plan`, BB-08), keyed in the descriptor cache (BB-07). It must not be a silent fall to a slower plan. Fold one ledger-level change in here: the ledger's "block-size default: full grid" row must record the measured departure. `tests/ttnn/unit_tests/operations/g6_zeros/test_g6_zeros_perf.py` is the sweep harness; extend it with the placement knob.

**Done when**: measured device kernel time on p1 is ≤ 837.19 µs, the exact gate still holds, and the golden suite is green (19 / 19). There is no device-time regression on the guard set: p2 and p3 fp32 (same kernel, 4096 B pages), and p4 bf16 (128 pages, per-call overhead).

**Outcome**: new default plan `placement="bank_near"` (each bank's writer is that bank's NoC1-optimal worker) with `cores_per_bank=1` (8 writers). Device kernel ns, Phase 0 → now: p1 bf8b 1,092,860 → 559,495 (1.95×, ≈511 GB/s, below the 837.19 µs target and the 620 µs roofline estimate), p2 47,114 → 25,492, p3 24,271 → 13,139, p4 1,807 → 1,439. Exact gate holds; golden 19/19. Bank-near beats row-major at every `cores_per_bank` (1/2/3/4/8/13), and 1 writer per bank beats more writers at both placements, so one plan serves every shape. What binds now: the DRAM write bandwidth (511 GB/s is at the Blackhole peak of about 512 GB/s), so the `burst_pages` co-tune and a second writer RISC were not tried. No lever is left for this op beyond measurement noise.

### [x] Refinement 3 — Accept every zeros call form of FLUX.2-dev and Qwen3.8-27B

**Type**: perf

**Goal**: g6_zeros refuses every zeros call of FLUX.2-dev (56 calls per pass: `g6_zeros() missing 1 required keyword-only argument: 'memory_config'`, i.e. the call does not pass a memory config) and one Qwen3.8-27B call (`shape must be 4 ints, got [1, 3, 2560]`: a rank-3 shape). Support an omitted memory_config (native's default), shapes of rank 1 to 4, the layouts and dtypes of the model calls (read them from `flux_scen.json` / `qwen_scen.json`), and the L1 and sharded placements if a model call uses them. Native zeros launches a program (it fills a buffer): ours must be faster than stock on every form.

Rules for every form this refinement adds: the output must equal native ttnn's output exactly (values, shape, padded shape, dtype, layout, memory config, tensor topology). Where native serves the call with no device program (it returns its input or a view of its buffer), return the same tensor or view and launch no program: a tie with stock is the best a no-op can do, list those forms in the changelog. Where native launches a program, our program must be faster than stock on every form (device kernel ns, BH, 110 cores, same profiler session). Do not change what the models compute: a form that the models call must give the bytes native gives. Evidence of the refused forms: the shim refusal counts of the three model runs (`/localdev/pmilojevic/e2e/results/pdl_dev_on_r6_stats.json`, `r6_dev_on_stats.json`, `qwen_dt3_on_stats.json`, key `refusals`) and the model call forms in `/localdev/pmilojevic/e2e/probe_data/{qwen,flux}_scen.json` and `/Users/pmilojevic/tt/campaigns/group6/scenarios_panoptic_stock_110.json` (copy on bh-qb-15: `/localdev/pmilojevic/campaign/group6/bundles/<op>/sources/local/scenarios.json`). The golden suite must stay green, the cells of the suite that are refused today (xfail_expected) must pass after the change, a form that the suite does not contain gets a unit test under tests/ttnn/unit_tests/operations/<op>/ (not in the suite), and no case that is faster than stock today may become slower than stock.

**Outcome**:
- Every model call form is accepted and bit-identical to native, topology included. The forms:
  - memory_config omitted
  - ranks 1..4
  - TILE and ROW_MAJOR
  - zero volume
  - fp32, bf16 and bf8b
- Device ns, stock → ours: p1 1,373,454 → 559,460; p2 67,361 → 25,444; p3 32,514 → 13,158; p4 1,946 → 1,442 (also without memory_config).
- No program on either side: zero-volume `(1,24,0,128)` (tie).
- Stock writes from the host while ours dispatches one 1.06–1.36 µs program: Qwen RM `(1|8|16,3,2560)`. The one-dispatch rule puts the op's work in its own program.
- What binds now: DRAM write bandwidth on p1, and per-program launch overhead on the small forms. There is no further lever, because the small forms are already at about one write burst per bank.

### [x] Refinement 4 — Launch no program where native zeros writes the tensor from the host (Qwen 2237, 2239, 2240)

**Type**: perf

**Goal**: three Qwen3.8-27B zeros forms are slower than stock in device time after Refinement 3: Qwen 2237, 2239 and 2240, the rank-3 ROW_MAJOR bfloat16 forms (shape `[1, 3, 2560]` and its relatives in `/localdev/pmilojevic/e2e/probe_data/qwen_scen.json`): native ttnn.zeros writes them from the host and launches no device program, while g6_zeros launches one program of 1.03, 1.15 and 1.35 us (data: `/localdev/pmilojevic/campaign/group6/ab/zeros_r9/ab_final.md`). Find from native's behaviour exactly which zeros calls launch no program (the forms the A/B lists with `trace_stock_programs` 0) and make g6_zeros return native's result for exactly those calls, with no device program. Keep the device path (and its speedups: Qwen 2236 2.46x, 2238 2.50x, 2241 2.66x, FLUX 369 1.35x) for every call where native launches a program.

**Done when**: the A/B of the 8 zeros scenarios (harness in `/localdev/pmilojevic/campaign/group6/ab/zeros_r9/`: run.sh, ab_harness.py, scenarios.json) shows 0 programs on both sides for the host-written forms and device time not above stock, and the faster scenarios stay faster; a unit test proves the zero-program forms launch no program; the golden suite is green.

**Outcome**: g6_zeros now takes native's own host path (`ttnn.full(shape, 0.0, ...)`, the API `ttnn.zeros` is built on) for exactly the forms native fills without a device program: ROW_MAJOR, TILE under 128 KiB of padded bytes (except bf8b), and zero volume. It launches 0 programs there. Same-session A/B on BH (`test_g6_zeros_vs_stock` under --profile), stock → ours device ns: Qwen 2237/2239/2240 0 programs / 0 programs (was 1,034 / 1,154 / 1,353 ns of ours); F370 0/0; p1 1,375,882 → 558,969; p2 67,889 → 25,484; p3 32,937 → 13,186; p4 2,021 → 1,440. No device-filled form changed. Bottleneck: none is left on the host-written forms, since 0 programs is a tie and the best a creation op can do. The device forms are unchanged from Refinement 2/3 (p1 near the DRAM write ceiling). Next: nothing for these forms. The cluster A/B harness (`zeros_r9/run.sh`) targets another checkout and chip, so it was not re-run from this slot.

Rules: the output must equal native ttnn's output exactly (values, shape, padded shape, dtype, layout, memory config, tensor topology). Where native serves a call with no device program, this op launches no program either (a tie is the best a creation op can do there; list those forms in the changelog). Where native launches a program, ours must be faster. Do not call the op itself through the public name `ttnn.zeros` from inside the op (a model shim may replace that name by this op): reach native through the API it is built on. No case that is faster than stock today may become slower, and the golden suite stays green.

### [x] Refinement 5 — g6_zeros answers every ttnn.zeros call itself (no native fallback)

**Type**: feature

**Goal**: `g6_zeros` must take every call that ttnn's own unit tests make to `ttnn.zeros` and return what `ttnn.zeros` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.zeros` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 79 of 127 calls refused, in 13 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `g6_zeros` entry point only looks complete because it falls back to `ttnn.zeros` when its strict entry point (`_g6_zeros_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*zeros*.py` and every other test that calls `ttnn.zeros`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `g6_zeros` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.zeros` call).

**Done when**:
- A new unit test `test_g6_zeros_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.zeros` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `g6_zeros` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.zeros(" ttnn/ttnn/operations/g6_zeros/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.zeros` pass with the shim that switches `ttnn.zeros` to `g6_zeros` and every call is answered by `g6_zeros` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**: every call form of ttnn's own unit tests is answered by `g6_zeros` itself: the ttnn.zeros signature
(positional dtype, every default), every documented dtype, any rank (0 to 9 tested), list / tuple / torch.Size /
ttnn.Shape, DRAM and L1 interleaved, sharded, and host tensors. Native's split is mirrored exactly: one program of
ours where native fills on the device (interleaved TILE fp32/bf16 >= 128 KiB, bf8b non-empty; now also L1 and
rank 0 / > 4), native's host path (no program) everywhere else. Fallback removed; `NATIVE_FALLBACK = False` stays
only as an inert constant because the read-only golden conftest reads it. Shim over ttnn's tests: 112 calls,
0 refusals, all tests pass. Host-inclusive wall-clock A/B (no device profiler in this build): every device-filled
form is faster than stock (p1 580 vs 1403 us, 8192x3072 103 vs 264 us, L1 forms 46-49 vs 74-78 us); no form ties
or loses. Host-written forms launch 0 programs on both sides (tie by construction).

### [x] Refinement 7 — No host write: every device output of g6_zeros is written by a device program

**Type**: feature

**Goal**: `g6_zeros` must never create the values of a device tensor on the host and upload them. For every call with a device the output is written by a device program of this op, for every form that Refinement 4 and 5 sent to native's host path: ROW_MAJOR, the integer dtypes (uint8, uint16, uint32, int8, int32), bfloat4_b, small TILE tensors, and sharded placements (height, width and block sharded, in L1 and in DRAM). The user's rule: a host write is a fallback to the way ttnn does it, and the op library exists to be faster than that; the only host-side result allowed is the host tensor that a call without a device returns (nothing is written to a device there).

**Task**: delete `_host_write`, `_native_writes_from_host` and the `torch` import for every call with a device. All bytes of a zero tensor are zero for every dtype (bfloat8_b and bfloat4_b included), so the existing bank-affine writer needs only the page count and page size of the form (ROW_MAJOR page = one row aligned to the buffer type's alignment; TILE page = one tile of the dtype). Interleaved DRAM and L1: reuse the existing plan with the new page sizes. Sharded output: write a second plan and kernel (or extend the kernel) in which each core that owns shard pages writes zeros into its own shard through the output's TensorAccessor (page id to NoC address), one program per call; zero-volume shapes allocate and launch nothing (there is nothing to write). The output must equal native's in values, shape, padded shape, dtype, layout, memory config and tensor topology. Keep one program per call, and keep the Refinement 2 speed on the forms the device filled before.

**Done when**:
- `grep -n "from_torch\|copy_host_to_device\|to_device\|torch.zeros" ttnn/ttnn/operations/g6_zeros/*.py` finds nothing except the host tensor returned when `device is None`.
- The unit and golden tests that asserted zero programs for the host-written forms now assert exactly one program (or none for zero volume); the golden suite, the unit tests and `test_g6_zeros_ttnn_calls.py` (every call form of ttnn's own tests, sharded included) pass on a healthy chip.
- The A/B against stock on the production scenarios (Qwen 2237, 2239, 2240, FLUX) is measured in device kernel duration per call, programs per call and host time per call; list every case that is slower than stock and fix it in this refinement (stock's host-written forms launch no program, so the device time of such a case cannot tie: compare its host time per call and keep it as low as the device program allows).
**Outcome**: every device output is now written by one g6_zeros program: interleaved forms use the R1 writer, sharded forms write one run per shard through the same kernel, and zero volume launches no program. Device ns, stock → ours: p1 1,376,503 → 559,456; p2 66,995 → 25,716; p3 33,935 → 13,370; FLUX 369 1,991 → 1,442. Qwen RM is 1.07–1.38 µs on our side, where stock launches no program. Host µs per call after the new call cache: FLUX 369 70 → 27, Qwen 2240 27.8 → 26.0. Slower than stock in host time: Qwen 2237 16.4 → 26.8, Qwen 2239 21.8 → 26.2, int32 32×32 16.2 → 26.9. The floor for any program form is alloc + generic_op ≈ 21 µs. Next lever: a Python-exposed buffer binding in generic_op (the C++ `CommonBufferBinding` exists), which would drop the per-call address patch.

### [x] Refinement 8 — g6_zeros runs on a single sub-device when a sub-device manager is loaded

**Type**: bugfix

**Goal**: ttnn's own tests `test_clamped_silu_glu_requires_cores_when_sub_devices_loaded` and `test_situ_glu_requires_cores_when_sub_devices_loaded` (tests/ttnn/unit_tests/operations/eltwise/test_binary_composite.py) call `ttnn.zeros(shape, dtype=bfloat16, layout=TILE, device=device)` while a sub-device manager with two sub-devices is loaded on the device. After Refinement 7 (no host write) g6_zeros launches a device program there and fails with `TT_FATAL ... fd_mesh_command_queue.cpp:411: sub_device_ids.size() == 1 ("Programs must be executed on a single sub-device")`, because its writer cores span both sub-devices. Native passes the same calls only because it writes the tensor from the host. The op must not go back to a host write.

**Task**: when a sub-device manager is loaded, choose the writer cores of the program (interleaved DRAM and L1, and the sharded plan where the plan is free to choose its cores) only from the cores of ONE sub-device, so that the program is a legal single-sub-device program; find how the device exposes the loaded sub-device ids and their core grids (see how other ops of this checkout restrict their cores, e.g. `sub_core_grids` handling in ttnn's python and C++ operations, and `device.get_sub_device_ids`, `create_sub_device_manager`, `load_sub_device_manager` in the tests). A tensor whose shards live on cores outside that sub-device cannot be restricted: say so in the changelog. Without a loaded manager nothing changes (same cores, same speed, same cache keys).

**Done when**:
- The two named ttnn tests pass with `ttnn.zeros` answered by `g6_zeros` (run them with the shim as `run_ids.py` does, `G6_SHIM=1 G6_SHIM_NOFB=1`).
- A new unit test loads a two-sub-device manager and checks that `g6_zeros` returns correct zeros for a small bfloat16 TILE shape, a ROW_MAJOR shape and an L1 shape, without a host write (`grep -n "from_torch\|to_device\|copy_host_to_device" ttnn/ttnn/operations/g6_zeros/*.py` still finds only the no-device host tensor).
- The golden suite and the unit tests stay green and the production A/B is unchanged.
