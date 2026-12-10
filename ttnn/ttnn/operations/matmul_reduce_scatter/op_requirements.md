# Operation Requirements: matmul_reduce_scatter

## Definition
- **Formula**: per device g of the group along `cluster_axis` (G devices), `P = Σ_g A[g] @ W[g]`; device p receives
  block p of P along `scatter_dim` (−2: rows `p·M/G : (p+1)·M/G`, −1: columns `p·N/G : (p+1)·N/G`), in bfloat16.
- **PyTorch Reference**: `eval/golden_tests/matmul_reduce_scatter/helpers.py::pytorch_matmul_reduce_scatter`
  (fp32 partials per device, summed over the group axis, `torch.chunk(total, G, dim=scatter_dim)[p]`).
- **Import Path**: `from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter`
- **Function Signature**: `matmul_reduce_scatter(input_tensor, weight, *, cluster_axis, scatter_dim=-2,
  topology=Topology.Linear, num_links=None, compute_kernel_config=None, memory_config=None) -> ttnn.Tensor`
  (A: (…, M, K), W: (K, N), per device, TILE, DRAM interleaved; output bf16 TILE).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

**Perf measurement on this board** (LoudBox 2×4, no wrap links): the flagged perf case (Kimi K2.7 o_proj,
`LOOSE_CASES[0]`, Ring G = 4 on a 1×4 TORUS_XY) cannot run here. Every perf refinement measures the flagged shape
through its **Linear G = 4 stand-in** — the golden cell with the same shape, dtypes, scatter_dim, links and fidelity,
and the same fp32-DEST datapath:

```
CCL_PERF_EXPERIMENTS=5 CCL_PERF_NODEIDS=ttnn/ttnn/operations/matmul_reduce_scatter/perf/verifier/nodeids_focus.json \
  CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile eval/golden_tests/matmul_reduce_scatter/perf_measure.py -s
python -m eval.ccl_perf compare ttnn/ttnn/operations/matmul_reduce_scatter/perf/verifier/base/golden00000.json <dir>/golden00000.json
```

Baseline (`perf/verifier/breakdown.md`): **242.7 µs fastest / 263.7 µs slowest**, SOL 61.8 µs (matmul-bound) →
3.93×, −180.9 µs. Stage ablations (`TT_MRS_ABLATE`, `CCL_PERF_QUICK=1`): operand read + multicast 152.7 µs (dram
term 40.1), matmul 83.5 µs (matmul term 61.8), transport 173.3 µs (eth term 45.9 Line / 34.4 Ring), local work 222.6
µs, transport exposed 20.1 µs. Guard set for no-regression (one per kernel path × schedule × residency regime):
`perf/verifier/nodeids.json` (the stand-in + 640×3072×7168 HiFi3 Linear: 379.7 µs) plus, per refinement, one
scatter_dim −2 W-CALL case (e.g. MiMo o_proj 2048×2048×4096 Linear) and one STREAM case (2560×8448×7168 Linear).

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]; **weight_dtype**: [bfloat16, bfloat8_b]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned
- **SUPPORTED op-specific axes**: cluster_axis ∈ {0, 1}, scatter_dim ∈ {−2, −1}, topology ∈ {Linear, Ring},
  num_links ∈ {1, 2}
- **Cores**: full grid — a (gx−1)×gy matmul rectangle in two 50-core halves (one per ring direction) + 2·L port
  cells on the column strip
- **Compute config**: fidelity from `compute_kernel_config` (default HiFi2); fp32 DEST always (a floor: the
  cross-chip adds run in DEST)
- **Golden baseline**: 485 / 1260 cells passing (supported_pass), 769 xfail_expected, 0 supported_fail /
  xpass_drift / xfail_wrong_mode (per verifier CLI, after the verifier's fixes)

### [x] Refinement 1 — Numerical configurability: bfloat8_b activations, bfloat4_b weights

**Goal**: add `ttnn.bfloat8_b` to `SUPPORTED["dtype"]` (the activation A) and `ttnn.bfloat4_b` to
`SUPPORTED["weight_dtype"]`, natively: dtype-driven CB page formats for `cb_act_window` (bf8b 1088 B) and
`cb_weight_window` (bf4b 576 B), the reader's per-dtype tile sizes, the compute's data-format reconfigs around the
in-DEST arrival add (SrcB = A window format), and `fits_l1` / residency on the smaller tiles (bf8b A halves the
A-resident footprint, so some plans change C / kb / mode — re-derive, do not pin). Wire `compute_kernel_config`
honestly: fidelity as given; `fp32_dest_acc_en` stays a floor (fp32 DEST always, per the prompt rule — record it);
accept and document `math_approx_mode` / `dst_full_sync_en` (or reject them in `validate()` with a reason). Cells that
fail structurally go to `EXCLUSIONS` with a reason, not to a separate refinement. Output stays bf16.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**: the only generality gap (`TARGET − SUPPORTED` = {dtype: bfloat8_b, weight_dtype: bfloat4_b}),
so it is also the last generality refinement; the queue is all perf after it. It unlocks the four bf8b-activation
production loose cases (`deepseek_v3_o_proj`, `glm53_o_proj`, `kimi_k3_o_proj`, `kimi_k31_o_proj`) — on this board
`kimi_k3_o_proj` (Linear) is the harness's default focus when no `CCL_PERF_NODEIDS` is given, so after this lands the
plain harness command measures something on this box. The flagged case's own contract (bf16 A, bf8b W, HiFi2,
fp32_dest_acc_en=False as a floor) is already fully SUPPORTED, so refinements 2–4 do not wait on this one. Keep the
unlock at the Phase 0 performance bar: no extra DRAM pass or per-tile handshake on the new formats; measure the
stand-in before / after for no regression. Tolerances: `helpers.TOLERANCES[bfloat4_b] = (0.99, 0.08)`.

**Done when**: the 769 `xfail_expected` cells (all `dtype = bfloat8_b` or `weight_dtype = bfloat4_b`) pass on this
board (any `EXCLUSIONS` entry carries a structural reason), the four bf8b-activation loose cases that are runnable
here pass, golden + acceptance + precision baseline green, `verify_supported` loud categories 0, and the stand-in's
fastest chip does not regress.

### [x] Refinement 2 — Speed up the operand DRAM → multicast path (flagged shape)

**Type**: perf

**Goal**: the flagged perf case (`LOOSE_CASES[0]`: Kimi K2.7 o_proj 640×2048×7168, A bf16, W bf8b, scatter_dim −1,
2 links, HiFi2, fp32_dest_acc_en=False as a floor; SOL 61.8 µs, matmul-bound) is 3.93× its SOL, and its local critical
path is the **operand movement**: reads + line multicast alone take **152.7 µs** against a 40.1 µs DRAM term (3.8×),
and they barely overlap the 83.5 µs matmul (local work 222.6 µs). Local work, not cross-device (no OVERLAP / TRANSPORT
label). On this plan (C = 2, M_ON_X, core 2×3, kb = Kt = 64, A CALL, W STREAM) each of the 10 W-line senders, per
piece, reads a whole 192-tile window, then one barrier, then a blocking handshake multicast to 9 receivers, then the
A family on the same RISC — strictly in series. Levers, from `ttnn/ttnn/operations/examples/master.md`: co-tune the
window (kb below Kt) with `D_stream` so the read of window k+1 overlaps the multicast of k and the matmul (the design's
"Overlap: kb = Kt" lamp; `double_buffer`, `trid_double_issue`); barrier every `batch` tiles instead of per window
(the planner's DM sweep: 16 with 20 senders, 32 with 10); a handshake-free / linked multicast or fewer handshakes per
round (`mcast_topology`, the "half-wide multicast" lamp); the A and W families on different RISCs / NoCs
(`split_reader`, `noc_placement`). Also fold in the L1-ledger surplus: when the halves cut columns, A is read twice
per chip (+2.6 MB here) — read it once and multicast it to both halves. Knob-turns (kb, D_stream, batch) first, then
the T2 kernel changes. No SUPPORTED change.

**Calculator**: `python3 .claude/tools/perf_calculator/estimate.py sweep ttnn/ttnn/operations/matmul_reduce_scatter/perf/dm_sweep_w_read.json --phase Planner`
(recorded in `dm_estimates.json`, id `aa6d82d8`): the W read with the current 10 senders / batch 32 = 53.0 µs (rank
6); 20 senders / batch 16 = 39.5 µs (rank 1, M_ON_Y). Measured W + A movement: 152.7 µs. The ~100 µs gap to either
row is the serial window schedule, which the model does not see — fix the schedule before changing the sender count
(M_ON_Y costs 25% more compute tiles per core on this shape, op_design "Data-movement search").

**Done when**: the stand-in's fastest chip improves by a measured device-ns win (`eval.ccl_perf compare`, report
measured / SOL and measured − SOL), the `no_xfer + no_math` ablation shows the operand path moving toward its 40 µs
DRAM term, the slowest chip does not regress, no regression across the guard set, golden green.

**Outcome**: stand-in fastest 242.7 → **212.6 µs** (3.44× SOL 61.8, measured − SOL 150.8), slowest 263.7 → 217.2;
operand path (`no_xfer+no_math`) 152.7 → 94.1 µs; local work (`no_xfer`) 222.6 → 110.5 µs; guard set all wins
(640×3072 HiFi3 379.7 → 262.3, MiMo 2048² sd −2 390.7 → 342.8, STREAM 2560×8448 2556 → 1849). Levers kept:
staggered senders (diagonal; W read off one NoC0 column), streamed family before the resident credit push (broke
the reader/matmul lockstep), bank-column W addressing (the read was issue-bound), async multicast (neutral, kept
live); multicast rounds parked at 0 (measured slower). Bottleneck now: transport (alone 173 µs > local 110.5).
The read alone is still 76 µs against a 44 µs estimate, and read and multicast do not overlap (shared NoC0).
Next: rotating per-window senders or a split NCRISC/BRISC issue, the multicast on the other NoC, and reading A once
per chip. Not done here because the op is transport-bound (Refinement 3).

### [x] Refinement 3 — Speed up the fabric transport and its overlap (flagged shape)

**Type**: perf

**Goal**: on the flagged shape the **transport alone** (no matmul, no operand reads) takes **173.3 µs** against the
eth term 45.9 µs (Line) / 34.4 µs (Ring) — 3.8×. Today only 20.1 µs of it is exposed because the local work is
slower; once refinement 2 brings the local work toward the ~85 µs matmul floor, transport is the critical path.
Two kinds, measured as each requires (`references/fused-ccl.md`):
- **TRANSPORT** (bench the port path in isolation against `fabric_ring_exchange`, 5.0 µs minimal exchange, and
  `fabric_reduce_scatter`, 16.4 µs + bytes / 74 GB/s): each port serves 25–50 matmul cores per piece **one core at a
  time** — mailbox wait → NoC read of that core's 6 tiles → read barrier → one 12 KB packet (P = 6 tiles caps the
  packet below the 14 KiB payload) with its own header → next core. Levers: pack several cores' tiles per packet up
  to the payload, pipeline the pull of core j+1 under the send of core j, `D_stage` / batch depth, the port reader's
  NoC (the "Port reader NoC" lamp: NoC1), port placement by hop distance to the Ethernet core.
- **OVERLAP** (measured in the op: op time minus the stubbed-exchange time on the fastest chip): chunk count C
  (first send earlier vs worse tiling), `finish_lag` (R5: hide a late arrival behind the next piece's matmul),
  the Line chain's farthest-first order.
Pattern pointers in `ttnn/ttnn/operations/examples/master.md`: `tensix_all_reduce_ring_transport` (T3),
`read_coalescing`, `double_buffer`. One T3-sized phase; do not bundle the matmul knobs into it. No SUPPORTED change.

**Done when**: the transport-only ablation (`TT_MRS_ABLATE=no_math,no_read`) drops by a measured margin, the
stand-in's fastest chip improves (`eval.ccl_perf compare`, measured / SOL and measured − SOL), the slowest chip does
not regress, no regression across the guard set, golden green, results deterministic (test_regression).

**Outcome**: stand-in fastest 212.6 → **156.7 µs** (2.54× SOL 61.8, measured − SOL 94.9), slowest 217.2 → 162.5;
transport-only 173.0 → 120.1 µs. TRANSPORT: grouped arrival signal (one flushed fabric increment per 8 cores, the
leader forwards locally; the flushed fused packet on every core halved the link rate), pipelined port pull with
cross-core send batches (neutral alone, kept live), ports in the top strip rows (tie, kept). OVERLAP: Line items in
estimated-arrival order (171.0 → 156.7); C = 4 was slower (205.9). Guard set: HiFi3 262.3 → 222.3, MiMo 342.8 → 275.6,
STREAM flat. Bottleneck now: the Line edge link carries 3.4 MB/link at ~28 GB/s on FABRIC_2D (bare-stream ceiling
38.5). Next: 14 KiB packets (scatter write across two cores' slots), finish_lag. Not done here: the link, not the
compute stalls, is the critical path after the order change.

### [x] Refinement 4 — Speed up the matmul stage: subblock, tiling and the idle strip cells (flagged shape)

**Type**: perf

**Goal**: the matmul alone is 83.5 µs against its 61.8 µs SOL (1.35×). fp32 DEST in half-sync limits the output
subblock to 4 tiles (2×3 cores get a 1×3 subblock); C = 2 gives 12 output tiles per core against 10.4 ideal; and
10 − 2L = 6 strip cells sit idle (the design's deferred regime R3, calc ≤ 8%). Levers (`master.md`:
`matmul_output_subblock`, `compute_block_size`): `dst_full_sync_en` (8 fp32 tiles per subblock, loses math/pack
overlap — the design's lamp), C / orientation via `_PLAN_OVERRIDES` re-ranked on the measured stages, spare strip
cells as extra matmul cores (the prompt's "size the split so neither side starves — measure"), and only if
measurement shows the fp32 floor costs perf, R4 adder cores. Knob-turns (T1/T2). No SUPPORTED change; precision must
not go below the floor (fp32 DEST stays wherever the cross-chip adds run).

**Calculator**: `python3 .claude/tools/perf_calculator/opgraph.py ttnn/ttnn/operations/matmul_reduce_scatter/perf/perf_focus_ring.json .claude/tools/perf_calculator/opgraph_examples/mrs_ring.py --opt strip=col --opt spare=idle --opt chunks=2 --opt add_on=workers`
→ 98.4 µs (Phase 0 design, C = 2); with spare cells working: 97.3 µs (C = 4) — a tie inside the model's band, so
it is filed on the measured 22 µs matmul gap, not on the model's 1%.

**Done when**: the `no_xfer + no_read` ablation (matmul only) moves toward 61.8 µs, the stand-in's fastest chip
improves (measured / SOL, measured − SOL), the slowest chip does not regress, no regression across the guard set
(including a HiFi3/HiFi4 case and a scatter_dim −2 case), golden green, precision baseline unchanged.

**Outcome**: matmul-only ablation 83.4 → **79.0 µs** (1.35× → 1.28× SOL 61.8; −5.2%) from the per-piece line
rotation (`LINE_ROTATE`, busiest core 48 → 46 tiles). The full op is flat at fastest 157.0 / slowest 161.9 µs (was
156.8 / 162.4; 2.54× SOL, measured − SOL 95.2 µs) because it is transport-bound (transport only ≈ 120 µs). Guard:
HiFi3 640×3072 222.2 → 215.7 µs, MiMo −2 and STREAM flat. DEST full sync (8-tile subblocks) measured flat on the
flagged shape and +3.8% on the K-blocked STREAM guard, so it is parked as a live knob (`DEST_SYNC = "caller"`). C = 4
is worse (199 µs full). The bf16-DEST probe shows the fp32 floor costs 0 µs, so no adder cores. Spare strip cells
cannot lower the per-core tile max on this tile grid. The matmul now sits at its whole-tile cycle floor plus ~9 µs of
scaffolding. Next: sub-line work splits or a smaller handshake floor, but only once the transport stops binding.
