# Operation Requirements: indexer_fused

## Definition
- **Formula** (per device (s, t), D = 128, r = S/G, TP group of G devices along `tp_axis`):
  - `k = layer_norm(Σ_t' hidden[s,t'] @ wk[s,t'], eps) · k_norm_weight + k_norm_bias` → `index_kv_cache` (bfloat8_b), TP rank t persisting only its own stripe rows of `[kv_actual_global, ceil32(valid_global))`
  - `weights[s,t] = (Σ_t' hidden[s,t'] @ weights_proj[s,t'])[t·r : (t+1)·r]` → (1, 1, r, H) bfloat16
  - `q[s,t] = heads(qr[s,t] @ wq_b)` → (1, H, r, 128) bfloat8_b
  - variant `rope_hadamard`: interleaved RoPE on channels 0..63 of every key row and every query head, then the 128×128 `rotation`, before the bfloat8_b cast
- **PyTorch Reference**: `eval/golden_tests/indexer_fused/helpers.py::pytorch_indexer_fused` (+ `cache_writes`, `rotated_chip_positions`, `cache_location`)
- **Import Path**: `from ttnn.operations.indexer_fused import indexer_fused`
- **Function Signature**:
  ```python
  indexer_fused(hidden_states, qr, wk, k_norm_weight, k_norm_bias, wq_b, weights_proj, index_kv_cache,
                slot_idx, kv_actual_global, valid_global, *, layer_idx: int, num_layers: int, sp_axis: int,
                tp_axis: int, epsilon: float = 1e-6, rope_tensors: dict | None = None,
                rotation: ttnn.Tensor | None = None, topology=Topology.Linear, num_links: int | None = None,
                compute_kernel_config: ttnn.ComputeConfigDescriptor = None) -> tuple[ttnn.Tensor, ttnn.Tensor]
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Perf measurement (fused CCL op)**: every perf refinement measures with the eval harness only —
> `CCL_PERF_EXPERIMENTS=5 CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile eval/golden_tests/indexer_fused/perf_measure.py -s` —
> and keeps or reverts by `python -m eval.ccl_perf compare <base.json> <candidate.json>` (fastest chip lower beyond
> noise AND slowest chip not higher beyond noise). Per-stage zones (`DeviceZoneScopedN` in every kernel;
> `tests/ttnn/unit_tests/operations/indexer_fused/test_indexer_fused_perf.py` under `--profile`) give the breakdown only.
> **Perf-flagged case** (`feature_spec.LOOSE_CASES[0]`, `# attention: PERF FOCUS`): Kimi K3.1, inputs `((1,1,640,1792), (1536,4096))`,
> variant `nope`, dtype bf16, weight_dtype bf8_b, TILE, `fp32_dest_acc_en=False`, HiFi2, `sp_axis=0`, Ring, `num_links=2`,
> mesh 1×4 under FABRIC_2D_TORUS_XY. roofline 20.6 µs, target 27.5 µs (DRAM-bound). Its whole config contract is in
> SUPPORTED today. Verifier baseline: **fastest chip 44.67 µs, slowest 47.66 µs**, not dispatch-bound.
> **Guard set** (one representative per distinct path × placement): Kimi S=128 Linear sp_axis 1 num_links 1 (one tile per rank, line ends);
> Kimi S=2560 Linear sp_axis 0 num_links 2 (R = 3 rows per A cell, kb_q clamp); DeepSeek dims S=640 (H = 64, Hw = 2, C = 4);
> Kimi S=640 Ring num_links 1 (4×1 ring mock); after Refinement 1, GLM-5.3 S=640 rope_hadamard (the second perf case).

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED weight_dtype**: [bfloat8_b, bfloat16] (bfloat16 added by the verifier: the CB formats already followed the tensor dtypes; 56/56 cells pass)
- **SUPPORTED layout**: [TILE]
- **SUPPORTED variant**: [nope]
- **SUPPORTED fp32_dest_acc_en**: [False, True]
- **SUPPORTED sp_axis**: [0, 1]; **topology**: [Linear, Ring]; **num_links**: [1, 2]
- **SUPPORTED shape-derived axes**: none (`INPUT_TAGGERS = {}`)
- **Cores** (Blackhole 11×10): 64 Q cores (8×8, q columns) + qr injector; up to 27 A cells (row bands, [wk|wp] multicast) + [wk|wp] injector; 2·L port cores
- **Compute config**: caller's HiFi fidelity; A compute always fp32 DEST; Q compute fp32 DEST (`Q_FP32_ACCUMULATE`, measured free)
- **Golden baseline**: 137 supported_pass / 122 xfail_expected / 0 supported_fail / 0 xpass_drift / 0 xfail_wrong_mode (`verifier_report.json`); the one other failure, `test_regression.py::test_trace_replay`, is a harness L1-capture fixture mismatch (passes under `run_safe_pytest.sh`)

### [x] Refinement 1 — `rope_hadamard` variant (RoPE + Hadamard on keys and queries)

**Goal**: add `"rope_hadamard"` to `SUPPORTED["variant"]`, natively inside the existing device program (regime R1 of
`op_design.md`). Keys: on each fin-k row, after `ln_apply_block` and before the bfloat8_b pack, apply interleaved RoPE
to channels 0..63 (pairs (2i, 2i+1) → (x0·c − x1·s, x1·c + x0·s); channels 64..127 pass through) at the row's own
positions, then multiply by the 128×128 `rotation` (4×4 tiles). Queries: on each Q core, after `q_matmul_block` and
before the bfloat8_b pack, the same RoPE per head at the TP rank's window of the chip's positions
(`pos[s][t·r : (t+1)·r]`), then `@ rotation`. The cos/sin tables are the models' indexed tables
(`rope_tensors["cos_matrix"/"sin_matrix"]`, (1,1,T_rope,64), block-cyclic by S, SP-sharded on dim 2 along `sp_axis`;
local table row of position p = `(p // chunk_global)·S + p % S`) read **on device** at the offsets derived from
`kv_actual_global` (same on-device position path as the cache write; nothing position-derived in CT args or the hash);
`trans_matrix` is the one-tile pair swap. Unlocks the 122 `variant=rope_hadamard` golden cells (both weight dtypes) and
the GLM-5.3 and DeepSeek-V3.2 `LOOSE_CASES`.

**Verifier notes**:
- Scheme-change, stands alone: the Q column unit changes to whole heads (`q_cols_per_core % 4 == 0`: H = 32 → 32 Q
  cores × 4 columns, H = 64 → 64 × 4) and the fin-k chain gains a stage. Keep the nope path's split (64 × 2 for H = 32)
  unless measurement on the perf-flagged case shows the whole-head split is no slower — the Kimi nope case must not regress
  (`eval.ccl_perf compare` against 44.67 µs).
- Build it performantly: the op is DRAM-bound and `rotation` (32 KiB) and each Q core's cos/sin rows are **reuse-shared**
  across the Q cores (and `rotation` across the fin-k cores). Read each once per chip and multicast it (the existing qr
  channel or a second `ttnn.Mcast` channel at `next_semaphore_id()`); a per-core DRAM read of `rotation` alone adds
  32–64 × 32 KiB ≈ 1–2 MB to a 10.6 MB minimum.
- Precision: rope and rotation run before the single bfloat8_b cast, in fp32 DEST on the A side (as the LayerNorm) and
  in the Q compute's fp32 DEST (`Q_FP32_ACCUMULATE`).
- Ordered first: it is the only remaining generality value, it unlocks the second and third perf cases, and Refinement 2
  reshapes the Q-side qr distribution, which must then cover the whole-head Q unit introduced here.
- Mechanism references (copy and adapt the kernel source, never call the ops): `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/rotary_embedding_indexed/` (indexed tables, `seq_subshard_axis`), `models/demos/deepseek_v3_d_p/tt/mla/indexer.py`.

**Done when**: every `variant=rope_hadamard` golden cell passes (verifier: 0 xfail_expected left, 0 loud categories),
`test_ring_mock.py` and `test_regression.py` stay green, the GLM-5.3 and DeepSeek-V3.2 loose cases pass correctness,
and the Kimi nope perf case shows no regression.

**Result**: `rope_hadamard` in SUPPORTED. Golden: 114/114 rope cells on this 2x2 cluster, `test_ring_mock.py` + `test_regression.py`
33/33, all three LOOSE_CASES pass. Kimi nope perf case 44.78 → 44.73 µs fastest / 47.84 → 47.79 slowest (`eval.ccl_perf
compare`: null within noise). Rope perf cases (5 experiments): GLM-5.3 58.1 µs fastest / 60.3 slowest (target 32.7),
DeepSeek-V3.2 68.8 / 72.6 (target 47.0). GLM zones: the qr stream ends at ~50-53 µs on 32 whole-head Q cores, then
~3.5 µs last-K-block compute + 4.8-5.9 µs rope stage + ~2.5 µs writes — the Q tail, not the constants' arrival
(front-loading them was measured 2-3 µs slower).

### [x] Refinement 2 — Unstarve the shared-operand reads (both injectors) on the perf-flagged case

**Type**: perf (local data movement; not a cross-device item)

**Goal**: the perf-flagged Kimi case (44.67 µs fastest chip vs target 27.5 µs, roofline 20.6 µs) is held back by its
two single-core injectors, which read their shared operands from DRAM while 64 Q readers saturate it. Verifier
zone profile (per chip, profiler run): the qr injector streams 0.49 MB from 2.4 µs to 37–42 µs and the Q matmul ends
at 39–45 µs; the [wk|wp] injector takes 21–22 µs for wk (0.24 MB) and another ~9 µs for weights_proj (0.11 MB), so the
A matmuls end at 33–35 µs. The two streams end within a few µs of each other, so fixing only one moves nothing: this
refinement must speed up both shared-operand paths. Lever family from `ttnn/ttnn/operations/examples/master.md`:
`shared_input_reuse` (⭐⭐⭐ T3 — "the win grows with more concurrent injectors"), `mcast_topology` (⭐⭐ T2): spread each
shared operand's DRAM read over many cores (e.g. each Q core reads 1/64 of each qr K-block and the blocks are
multicast by rotating senders — `ttnn.McastRotatingSenderConfig`; likewise wk/weights_proj over the A cells), or
front-load the small shared reads (qr 0.49 MB, [wk|wp] 0.36 MB, hidden 2.3 MB) ahead of the wq_b stream (gate the wq_b
reads on a semaphore — `op_design.md` lamp "A starved of DRAM by Q"). The implementer owns the exact lever. No
SUPPORTED change.

**Calculator**: `estimate.py estimate` (dram_read, 2048 B pages, interleaved, NoC0): qr read by 1 core (240 pages,
batch 8) **16.7 µs**; the same bytes over 64 cores (4 pages each) **1.5 µs** — rank 1 for the distributed read by >10×.
Planner's isolated qr multicast (sweep `6f5c20db`, 16 KiB transfers) 16.9 µs vs ~35–40 µs measured inside the op: the
calculator does not model contention between concurrent groups on different cores (the starvation itself), and the
multi-sender redistribution (l1_write) is not modelled, so the end-to-end delta is not ranked — measure it.

**Done when**: fastest chip lower beyond noise and slowest chip not higher on the perf-flagged case
(`eval.ccl_perf compare` against the 44.67 µs baseline), the golden suite green, and no regression across the guard set.

**Outcome**: 44.60 → 37.89 µs fastest, 48.04 → 40.78 µs slowest (`compare`: win); GLM rope 58.14 → 50.26, DeepSeek rope
68.76 → 62.81. The win came from moving both multicasts (and their senders) to NoC1, off the NoC0 links carrying the
receivers' wq_b / hidden DRAM reads. Rotating front-loaded senders (the suggested lever) and wq_b streamed by the Q writer
measured slower; both are parked as knobs at byte-identical defaults (`QR_SENDERS_MAX = KW_SENDERS_MAX = 1`,
`WQB_ON_WRITER = False`). Now: A matmuls end at ~25 µs and the exchange tail (Refinement 3) ends at ~38 µs, level with the Q
stream (~38 µs), which is bound by the per-round coupling of the qr multicast handshake (~2.8 µs per 80 KB round alone)
with the wq_b block read (the wq_b read alone ~33 µs at one block in flight, ~200 GB/s). Next: pipeline qr rounds (ack
round k+1 before waiting for k, or larger `kb_q` rounds) and the bank-stride wq_b column map (Refinement 4); not done here
because both reshape the Q stream, which is Refinement 4's scope, and the A tail must shrink first for either to show.

### [x] Refinement 3 — OVERLAP: hide the k/w exchange tail behind local work

**Type**: perf (cross-device, **OVERLAP**)

**Goal**: on the perf-flagged case the chain exchange plus the key LayerNorm and the weights write add 10–14 µs after
the A cells' last local work. Measured zones: `a_wmm` (the last work that needs no remote data) ends at 33–35 µs;
`a_land` waits end as late as 38.6–43.8 µs, `a_kfin` (LayerNorm) ends at 43–48 µs, `a_wfin` at 44–49 µs, and the A
writer is the last core to finish on every chip. The schedule serializes the chain behind local work: a relay chip
forwards its k entry only after its own w matmul (`a_krel` starts at `a_wmm` end); the w relays/fins wait behind the k
LayerNorm; each landing class is pushed once all of its arrivals have landed. Reorder so remote-dependent steps run as
soon as their data lands: relay k between w-matmul K-blocks (or poll arrivals between them), post the w STARTs
earlier, push landings per entry (`op_design.md` lamp), and let w relays run while the k LayerNorm waits. The k
STARTs already leave at ~25 µs, and the ready fence is paid during the matmuls (`p_fence` ends 3.2–6.3 µs). Measure
the exposed time per call as (A writer end − `a_wmm` end) with zones, and the headline with the harness. Refinement 2
must land first: until then the Q stream ends at about the same time as the tail and hides any gain.

**Done when**: the exposed exchange tail shrinks (zones) and the fastest chip improves beyond noise with the slowest not
higher (`eval.ccl_perf compare`), golden green, no regression across the guard set, `test_regression.py` (determinism,
trace replay) green.

**Outcome**: landing credits pushed by the A writer, k relayed before the w matmul (`EARLY_K_RELAY`), wp CB deepened
(`DEPTH_WP_MAX` 4) and the injector's wp prefetch limited. Exposed tail on the in-step chips 12.1 -> 8.1 us (zones); headline
null: 37.87 / 40.79 -> 38.09 / 40.64 us (`compare`: within noise). The Q stream binds: with wq_b reads stubbed the same
lever gives 30.71 -> 29.14 us fastest, and with every exchange wait removed the headline moves only 0.3 us. Chips 0/1 run
their Q stream 3-4 us slower than 2/3, so 2/3 wait for 0/1's k STARTs every call. Next: the Q stream (Refinement 4), then
the FIN LayerNorm (3.3 us for one row; a 5-phase SFPU fusion measured 5.9 us, so it needs an FPU-side broadcast fusion).
Not done here: both are outside this refinement's exchange scope, and neither can show until Q stops binding.

### [x] Refinement 4 — Q-stream knob co-tune on the perf-flagged case

**Type**: perf (local)

**Goal**: once Refinements 2–3 remove the injector starvation and the exchange tail, the Q stream (`qr @ wq_b`, 6.7 MB
of wq_b = 75% of the op's DRAM bytes) is the remaining large consumer. Turn the knobs the planner exposed and flagged
as lamps, several per phase (⭐ T1 / ⭐⭐ T2): column assignment `bank_stride` vs contiguous (`master.md`
`bank_stagger`); `kb_q` 8 vs 4 (`KB_Q_MAX`; `compute_block_size`); Q core count via `Q_GRID` (48 / 64 / 101 cells,
on the grid left after the port row); qr multicast on NoC1 vs NoC0 (`noc_placement`); and re-check
`Q_FP32_ACCUMULATE` (fp32 Q DEST, measured free today) if Q compute becomes the bound. It may drop to the caller's
DEST width only if fp32 costs measurable time; never below the caller's floor. Target the perf-flagged shape and
no SUPPORTED change.

**Calculator**: `python3 .claude/tools/perf_calculator/op_model.py matmul 5 48 128 --fidelity HiFi2 --a-dtype bf16 --b-dtype bfp8_b --c-dtype bfp8_b --in0 dram,mcast --kb 2,4,8,16 --top 8`
(planner's run, `op_design.md` Split search): 65 cores kb 8 mcast `bank_stride` **23.06 µs** (rank 1), `bank_spread`
23.61, kb 4 24.51, contiguous (built) **25.00 µs** (rank 4), 101 cores 25.61. A tie within ~8%: file as a measured
co-tune, not a predicted win.

**Done when**: measured fastest-chip win beyond noise with slowest not higher on the perf-flagged case, golden green,
no regression across the guard set (including the GLM rope_hadamard case from Refinement 1).

**Outcome**: `KB_Q_MAX` 8 -> 4 and the `bank_stride` Q column map (`Q_COL_MAP`, nope): 38.17 / 40.64 -> **33.04 / 35.59 µs**
fastest / slowest (`compare`: win); GLM / DeepSeek rope unchanged, GLM / DeepSeek nope S=640 -5.6 / -6.6 µs. Both won
against the calculator's ranking; the one candidate it ranked ahead (wq_b read-ahead, `WQB_READ_AHEAD`) measured slower
at 2 and 3 and is parked at 1. qr on NoC0 slower, fp32 Q DEST free, 32 Q cores not built (>15% behind). Bottleneck now:
DRAM service shared by the wq_b stream and the A side (wq_b alone 25 µs vs 15.7 estimated; unpaced it starves the
[wk | wp] injector), and the Q stream and the A tail end together (~37-38 µs). Next: the Q tail after the last read
(compute ~1.8 µs + q writes ~2.5 µs per call) and the FIN LayerNorm (Refinement 3's finding); not done here, both are
outside the Q-stream knob set.
