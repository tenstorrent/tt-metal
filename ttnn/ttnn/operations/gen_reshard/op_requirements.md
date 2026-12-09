# Operation Requirements: gen_reshard

## Definition
- **Formula**: `out[i] = in0[i]` for every logical index `i`. `out` is held BLOCK_SHARDED in L1 on the placement `memory_config` names, and `in0` is unchanged. For bfloat8_b every tile moves as stored, shared exponents included.
- **PyTorch Reference**:
  ```python
  def pytorch_gen_reshard(input_tensor, memory_config=None):
      return input_tensor.clone(memory_format=torch.contiguous_format)
  ```
- **Import Path**: `from ttnn.operations.gen_reshard import gen_reshard`
- **Function Signature**: `gen_reshard(input_tensor: ttnn.Tensor, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor`. `input_tensor` is rank 4, bfloat8_b, TILE, BLOCK_SHARDED L1. `memory_config` is BLOCK_SHARDED L1 with a shard spec. The output has the input's shape, dtype and layout, in `memory_config`.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape**: `TARGET` (`feature_spec.py`) equals Phase 0 SUPPORTED (`dtype: [bfloat8_b]`, `layout: [TILE_LAYOUT]`), so `TARGET − SUPPORTED = ∅`. No generality refinement exists to file. Placements are case arguments, not axes, and every legal placement pair is already served. Following the 2:1 cadence rule with the generality candidates exhausted, every phase below is a measured perf refinement. All target the perf-flagged loose case P (`LOOSE_CASES[0]`), whose full contract (bfloat8_b, TILE, BLOCK_SHARDED L1 on both sides, no compute config) is already SUPPORTED.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat8_b]
- **SUPPORTED layout**: [TILE_LAYOUT]
- **SUPPORTED shape-derived axes**: none (`INPUT_TAGGERS = {}`). Any rank-4 shape with H, W multiples of 32, and every legal block placement on either side.
- **SUPPORTED op-specific axes**: none
- **Cores**: out's block-holder rectangle (P: 64 cores, O1: 56 cores). Two issuers per core (RISCV_1, RISCV_0). The NoC per issuer comes from the `balanced` route-model policy.
- **Compute config**: none (no compute kernel)
- **Golden baseline**: 9 / 9 registry cells passing (12 / 12 tests incl. 3 regression); verifier CLI: 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode
- **Perf baseline (P)**: 1637 ns Tracy `DEVICE KERNEL DURATION` (warm median); 1980–2041 ns golden `device_kernel_ns`; stock 1990 ns

### [x] Refinement 1 — Cut P's busiest NoC link

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags P as the mandatory perf target: `(1,1,2048,1024)` bfloat8_b TILE, in0 on (0,0)-(10,9) shard (224,96) ROW_MAJOR, out on (0,0)-(7,7) shard (256,128) ROW_MAJOR. Its perf goal: faster than stock (1.99 µs) and within 1.35× of the lead's hardware bound; exact gate. The route model in `gen_reshard_program_descriptor.py` (dimension-order, BH virtual coordinates; `probes/probe_024.py`) says P is link-bound:
- P's sources lie east/south of their targets, so the shipped `balanced` policy puts 121 of 128 issuers on NoC1.
- The busiest NoC1 link carries 64 tiles, about 1088 cycles at 64 B/cycle. That is the largest single term of P's ~2200-cycle span.
- Per-issuer NoC choice cannot go below 64.
- Per-piece choice reaches 56 in a host-only greedy (`probes/probe_025.py`). Finer splits that use both NoCs from one issuer (per run or per row group, wrapped NoC0 routes included) may go lower.

Lower P's busiest-link load and measure it. The `noc_placement` entry of `ttnn/ttnn/operations/examples/master.md` describes the NoC-selection lever (NoC0 east/south, NoC1 west/north). Before building, check the model against the device: the existing `fixed` / `wrap_free` / `balanced` A/B in `test_gen_reshard_noc_policy_perf.py` should rank P's device-ns the way the modeled busiest link ranks them. If it does not, find the real bound before spending this lever. The kernel's per-run NoC must come from an O(1) per-core encoding (e.g. a host-chosen threshold per issuer). A per-run list in RT args breaks BB-04, because its size grows with the placement. Same-NoC-only issuers keep dedicated mode. Anything else stays in `DM_DYNAMIC_NOC` and keeps one barrier per NoC it used. No SUPPORTED change.

**Verifier notes**:
- First perf phase because the link term is the largest modeled term and this change reshapes the issue loop. Refinement 2's ordering and split knobs are tuned on top of that loop.
- I3 (busiest link 112 tiles) and O1 (128) are the slowest cells in the guard set. They will likely move with this lever and must not regress.
- The cache key must gain any new policy knob (BB-07).
- Do not touch the launch skew: it is dispatch-side and outside the op.

**Done when**: Tracy `DEVICE KERNEL DURATION` on P improves beyond noise (> 3%) on a fresh kernel cache, and golden `device_kernel_ns` for P moves the same way. The golden suite stays green (exact gate) and `test_gen_reshard.py` passes in plain and `--dev` mode. No regression on the guard set: one representative per distinct kernel path × placement, which here is I0 (all-local, one run per issuer), I3 (COL_MAJOR input, transpose links), I5 (every tile crosses, grid off origin) and O1 (COL_MAJOR output off origin, 5-over-3 shards, 56 cores).

**Outcome**:
- Measured (Tracy `DEVICE KERNEL DURATION`, fresh kernel cache, 5-call medians): P 1641 → 1532 ns (−6.6%; two earlier sessions −9% to −10%). Golden `device_kernel_ns` for P in a same-session control: 1996 → 1782 (test_op) and 1942 → 1821 (loose). O1 2845 → 2688. I0, I3 and I5 plans are unchanged.
- Lever: the per-issuer p-norm NoC search (`SPLIT_SHAPE="issuer"`) lowers P's modeled busiest link from 64 to 48. Per-issuer choice was not floored at 64; the greedy had stopped in a local optimum.
- The model ranks per-issuer plans like the device does, but not intra-issuer cuts:
  - `cut` (modeled 40) measured 1698 on P and +20% on I5.
  - An issuer's reads on its second NoC take ~300 cycles longer to issue. Same-NoC segmenting costs nothing.
  - `cut` and `SPLIT_WRAP_WEIGHT` stay as live, non-default knobs.
- Bottleneck now: NoC1 link transfer at 48 tiles, plus the ~300-cycle per-issuer fixed cost, plus ~450 ns of dispatch-side launch skew.
- Next to try: give the model a term for request injection behind passing response packets, so cross-NoC splits are priced right; or interleave per-run NoCs inside an issuer. Both need calibration runs outside this refinement's scope, and Refinement 2's ordering levers change which links are busy when, so they are best tuned together.

### [x] Refinement 2 — Trim P's per-issuer fixed cost and co-tune issue order

**Type**: perf

**Goal**: P's per-issuer timeline (Tracy device log, cycles) has three costs outside the link-transfer term:
- **Fixed cost before the first read**: about 300 cycles per issuer. I0, with one 16-tile run per issuer, still spends 310–330 cycles in `RESHARD-ISSUE`: arg loads, sharded `TensorAccessor` construction, first `get_noc_addr`, zone markers.
- **Late BRISC start**: BRISC kernels start ~90–140 cycles after NCRISC on the same core, yet both issuers get equal row halves.
- **Egress collisions**: every issuer starts at its top-left piece, so in P up to 4 out cores pull from the same in core's egress at the same moment.

Speed P up using the relevant ⭐/⭐⭐ levers in `ttnn/ttnn/operations/examples/master.md`:
- `bank_stagger`: rotate each core's piece walk by its block index. This is the design's start-piece lamp.
- `split_reader`: issuer split shape and ratio — even/odd rows, or an uneven split that gives the later-starting RISC fewer rows. This is the design's split lamp.
- Get the first run in flight before the rest of the setup.
- Per-piece `noc_async_read_one_packet_set_state` + `_with_state`, clamped to ≤ 15 tiles per transfer (the design's mechanism cap).

Each lever is a compile-time or host switch, so several can be measured in one phase. Co-tune them, and keep only measured wins. No SUPPORTED change.

**Verifier notes**: these levers are cheap and can be measured independently of each other. They run after Refinement 1 because rotation and split shape change which links are busy at which moment, so their best setting depends on the NoC assignment Refinement 1 lands. This is a soft order, not a hard dependency: if Refinement 1 ends in a measured null result, tune these on the current loop. The ~500-cycle cross-core launch skew is dispatch-side and is not a target here.

**Done when**: Tracy `DEVICE KERNEL DURATION` on P improves beyond noise (> 3%) over the Refinement 1 result on a fresh kernel cache, and golden `device_kernel_ns` for P moves the same way. The golden suite stays green and `test_gen_reshard.py` passes in plain and `--dev` mode. No regression on the guard set I0 / I3 / I5 / O1, as in Refinement 1.

**Outcome**:
- Measured (Tracy `DEVICE KERNEL DURATION`, fresh kernel cache, same-session medians of 3): P 1533 → 1408 ns (−8.2%). Four other sessions gave −6.9% to −9.4%. Golden `device_kernel_ns` for P in a same-session control: 1829 → 1718 / 1768 (test_op) and 1831 → 1737 / 1779 (loose). Guard set: I0 −1%, I3 −1.9%, I5 0%, O1 −1.4%. Everything is bit-exact.
- What won: per-piece one-packet state reads (`STATEFUL_READS`, 3 NIU stores per row instead of 6). P's critical path was BRISC's issue loop at ~60–100 cycles per read. I0/I3/I5 also issue their single run before the walk (`EARLY_FIRST_RUN="single_run"`), measured at −1% to −5% there.
- What lost, kept as live non-default knobs:
  - Run-granular split and modeled-balanced split: +2–10% on P, +10–22% on I0/I3.
  - `stagger` and `local_last` piece orders: +4–10% on P. A same-NoC two-segment ablation measured equal, so the order is what loses, not the segments.
  - Early first run on every issuer: +5% on P.
- Bottleneck now: 53 of 64 P cores finish issuing >350 cycles before their data lands, and end times cluster at ~1750 cycles whatever the launch time. P is link-bound on NoC1's westward row links, fed below saturation, plus ~450 ns of dispatch-side launch skew. The late-launched west cores remain issue-bound (~250 cycles of setup before the first read).
- Next to try: link-aware NoC/route assignment priced with the request-injection term Refinement 1 named, now that issue cost has dropped and cross-NoC switches may pay. Not tried here: it is a NoC-assignment change (Refinement 1's lever) that needs new calibration, and the cut shape still measured +8–18% with stateful reads.

### [x] Refinement 3 — gen_reshard answers every ttnn.reshard call itself (no native fallback)

**Type**: feature

**Goal**: `gen_reshard` must take every call that ttnn's own unit tests make to `ttnn.reshard` and return what `ttnn.reshard` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.reshard` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 2 of 2 calls refused, in 1 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `gen_reshard` entry point only looks complete because it falls back to `ttnn.reshard` when its strict entry point (`_gen_reshard_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*reshard*.py` and every other test that calls `ttnn.reshard`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `gen_reshard` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.reshard` call).

**Done when**:
- A new unit test `test_gen_reshard_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.reshard` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `gen_reshard` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.reshard(" ttnn/ttnn/operations/gen_reshard/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.reshard` pass with the shim that switches `ttnn.reshard` to `gen_reshard` and every call is answered by `gen_reshard` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**: SUPPORTED dtype widened to every tiled dtype (the kernel moves whole tile pages as stored); fallback removed; ttnn's `test_reshard_conv` (2 calls) answered 2/0 through the shim. Device ns (Tracy): P bfloat16 g6 1979 vs stock 3505 (−44%); the bfloat8_b production path is unchanged device code. Loss: the reshard_conv 224x384 1x3→1x4 bfloat16 placement (84 tiles) g6 ~1000 vs stock 784–850; empty-kernel floor 130 ns, so ~870 ns is data movement, every NoC/issuer knob lands 976–1267. Next: model local (same-core) pieces and the single-row east-flowing remote traffic for this tiny grid; not done because it is not a production scenario.

### [x] Refinement 4 — ttnn.reshard on ROW_MAJOR tensors

**Type**: feature

**Goal**: `gen_reshard` must take ROW_MAJOR tensors. Today it refuses every one with `UnsupportedAxisValue: gen_reshard: layout=Layout.ROW_MAJOR not in SUPPORTED [Layout.TILE]`: 24 of the 26 ttnn tests that call `ttnn.reshard` fail on it and pass with stock (test_reshard.py; ids in `ttnn_pinned_test_failures.md`). The op must answer each with the result and output memory config stock gives (every sharded-to-sharded combination the tests use: height, width and block sharded, L1 and DRAM, different shard shapes and grids, ROW_MAJOR shards with pages of any size the native op takes), with its own program(s). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; a call stock answers as a view or without a program stays so; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read the failure file and the ttnn tests of `ttnn.reshard`; (2) with black-box calls to the native op (public API only; do not open its implementation) list which ROW_MAJOR input and output shard specs, buffer types, dtypes and shard orientations it takes and what it returns; (3) widen the op to take ROW_MAJOR (page-based shards: the page is the shard width in elements times the element size) without slowing the TILE path; (4) add `test_gen_reshard_row_major.py` that replays the failing call forms against `ttnn.reshard` on the same inputs and compares outputs and memory configs; it fails before the change and passes after.

**Done when**:
- The 24 listed tests pass with the op swapped in.
- The golden suite and the unit tests pass; the A/B against stock in device kernel time (median of 11 launches, same session) shows no case that was faster before is slower now.
- How to run ttnn's tests with the op swapped in (no native fallback): tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests (copy of tests/ of 110f5ad9536); run from that directory with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=reshard G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>` (the shim swaps `ttnn.reshard` for `gen_reshard`; a refused call fails the test). The failing test ids are in `ttnn_pinned_test_failures.md` in the op folder.

**Outcome**:
- 24/24 pinned tests pass with the op swapped in, and every call is answered by gen_reshard.
- Device kernel time vs stock, medians of 11, same session:
  - L1 input: 341–399 ns vs 841–1116 ns (−56% to −68%).
  - DRAM input: 986–1055 ns vs 1040–1188 ns (−2.7% to −16%).
- TILE path unchanged: P, I0, I3, I5 and O1 are within noise before vs after.
- DRAM path: PUSH helpers with one early read per task. Its wall is DRAM read latency (~385 ns), plus one helper→holder write round trip (~285 ns), plus ~390 ns of launch and setup. Next lever: place helpers near their DRAM bank and their holder. Not done: every case already beats stock.
