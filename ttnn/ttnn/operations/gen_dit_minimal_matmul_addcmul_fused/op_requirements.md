# Operation Requirements: gen_dit_minimal_matmul_addcmul_fused

## Definition
- **Formula**: `out[s, m, n] = R[s, m, n] + scalar · (Σ_k A[s, m, k] · B[k, n] + bias[n]) · G`, with `G = gate[n]`
  (broadcast row) or `gate[s, m, n]` (full). The leading dims of A fold into the rows (each slice tile-padded on its own);
  R and a full gate are indexed by folded tile row (their own leading dims may differ from A's). Order fixed: bias, then
  gate · scalar, then the residual.
- **PyTorch Reference**:
  ```python
  def reference(A, B, scalar, R, G, bias=None):
      k, n = B.shape[-2], B.shape[-1]
      y = torch.matmul(A.float(), B.float().reshape(k, n))
      if bias is not None:
          y = y + bias.float().reshape(n)
      g = G.float()
      g = g.reshape(n) if g.dim() < 2 or g.shape[-2] == 1 else g.reshape(y.shape)
      return R.float().reshape(y.shape) + scalar * y * g
  ```
- **Import Path**: `from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused`
- **Function Signature**:
  `gen_dit_minimal_matmul_addcmul_fused(matmul_input_tensor, matmul_weight_tensor, scalar: float, addcmul_input_tensor1,
  addcmul_input_tensor2, bias_tensor=None, *, config=None, memory_config=None, dtype=None, compute_kernel_config=None)
  -> ttnn.Tensor` (stock `ttnn.experimental.dit_minimal_matmul_addcmul_fused`'s signature; `config` is never read).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape.** `TARGET − SUPPORTED` is only two axis values: `gate_dtype ∈ {bfloat8_b, bfloat4_b, float32}` and
> `addcmul_memory = sharded`. Both are knob-turns in the Blocking Model (the gate's CB format; accessor arguments plus
> the L1 budget). They are Refinements 1 and 2. **The perf-1 contract is already in SUPPORTED at Phase 0**: the
> PERF FOCUS case (Qwen-Image wo) runs bf16 A / B / residual / gate, a broadcast gate, no bias, LoFi, fp32 DEST, a native
> config, DRAM interleaved, output bf16, and every one of those values is supported today. So R1 / R2 unlock no part of
> it, and the perf slots measure the real flagged config from day one. After R2 the generality queue is empty. Every
> later slot is perf, on the two flagged LOOSE_CASES only.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16, bfloat8_b, bfloat4_b, float32]; **weight_dtype** (B and the residual): the same four
- **SUPPORTED gate_dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED fp32_dest_acc_en**: [True, False]
- **SUPPORTED shape-derived axes**: gate ∈ {broadcast, full}; alignment ∈ {tile_aligned, k_non_aligned, n_non_aligned,
  m_non_aligned}; a_batch ∈ {single, folded}
- **SUPPORTED op-specific axes**: bias ∈ {none, bias}; addcmul_memory ∈ {interleaved} (A, B, the bias and the output take
  every placement: DRAM / L1, interleaved / sharded, DRAM width-sharded B)
- **EXCLUSIONS**: none
- **Cores**: the whole grid (110 of 110 on every LOOSE_CASE). Regimes R1 / R1a / R1b / R1b-bank / R1e / R1g are chosen per
  shape by `split_cost`.
- **Compute config**: any fidelity / approx / `dst_full_sync_en`, both DEST widths; default HiFi2 + fp32 DEST
- **Golden baseline**: 617 supported_pass, 0 supported_fail / xpass_drift / xfail_wrong_mode, 1549 xfail_expected,
  1 invalid_unexpected (the translated refusal test, see verification_report.md), 12 no_axes (regression tests)

### [x] Refinement 1 — Gate dtypes: bfloat8_b, bfloat4_b, float32 (fp32 gate multiplied at fp32)

**Goal**: add `ttnn.bfloat8_b`, `ttnn.bfloat4_b` and `ttnn.float32` to `SUPPORTED["gate_dtype"]`, for both gate kinds
(broadcast row and full), both DEST widths and every A / B dtype. This moves the 1536 cartesian `test_op` cells and the
4 translated `*fp32_gate*` cells out of `xfail_expected`. `cb_gate_row` / `cb_gate_tiles` already take the gate's own
format, and the L1 solve and the R1e row tail are already priced in `g_tile_bytes`. The work is the format and precision
surface:
- **float32 gate under fp32 DEST, full gate**: unpack `cb_gate_tiles` straight to DEST (`UnpackToDestFp32`), so the
  SFPU `Addcmul` multiplies the gate at fp32. The prompt rule prefers this, and stock does it.
- **float32 gate under fp32 DEST, broadcast gate**: the `UnaryBcast<Row>` srcB path truncates the gate to tf32. Use the
  design's mechanism instead (op_design.md, "TARGET values as regimes"): the reader materializes the broadcast tile
  (row 0 replicated, `block_n` tiles once per block, local L1 copies) into `cb_gate_row`, and compute reads it with
  `CopyTile<…, InputTileMapping::Row>` unpacked to DEST. Under 16-bit DEST, `UnaryBcast` is exact enough.
- **The same `UnpackToDestFp32` lever on the residual** when it is float32 under fp32 DEST. Phase 0 sends it through srcA
  (tf32, a documented deviation). The precision baseline shows the cost: `fp32_full` has a got/true ratio median of
  0.99948, a −5e-4 bias that matches tf32 truncation. It is inside the `(float32, True)` limit but is free to remove
  here.
- **The R1e row tail** (`r1e_row_tail`) carries the broadcast gate row in its own dtype after the bias row. Check the
  byte offsets when the gate and the bias differ in dtype, and for bfp formats, whose tiles are not a multiple of B's
  tile.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**: no ordering dependency on R2. It lands first because it is the larger cell count (1536 cells), and
the reader-side materialized fp32 gate row touches the same reader rows code R2's accessor changes do, so doing R1 first
means R2 extends finished code. Cells that fail out of the box go to `EXCLUSIONS` only if they are structural
capability gaps with no interpretable metric. A `numerical-precision` failure on a bfloat4_b gate stays failing and
gets a follow-up `Refinement 1b`, never an EXCLUSION. Keep the unlock performant: the materialized broadcast tile is
built once per block (not per tile row), and the bf16 broadcast path, which is the perf-focus config, must not change
(no new reconfig in its chain).

**Done when**: `SUPPORTED["gate_dtype"]` holds all four dtypes; the 1536 gate-dtype cartesian cells and the 4 translated
fp32-gate tests pass; `verify_supported` shows 0 supported_fail / xpass_drift / xfail_wrong_mode; acceptance and
precision-baseline tests stay green; Qwen wo and FLUX to_out device time does not regress (> 2 %).

### [x] Refinement 2 — Sharded residual / gate (`addcmul_memory = sharded`)

**Goal**: add `"sharded"` to `SUPPORTED["addcmul_memory"]`, so the residual and / or the gate may be height-, width- or
block-sharded in L1. This moves the 9 sharded `test_op_feature` cells (`residual_l1_{height,width,block}`,
`gate_l1_{height,width}`, `gate_full_l1_{height,width,block}`, `all_l1_block`) from `xfail_expected` to passing. The
cuts are along the independent m / n axes, so every core's epilogue stays self-contained (knob-turn, no new topology).
The pieces:
- the residual and gate `TensorAccessorArgs` CT args already come from the tensors. Confirm that the
  `out_rows::read_row` page map (`trow · n_tiles + col`) resolves sharded pages through the accessor under every
  regime, including the R1b-bank column stride and `bank_perm` slot order, and under the R1g / R1e row paths;
- `l1_tensor_bytes_per_core` already counts the largest shard. Confirm the budget on `all_l1_block` (A, the residual,
  the gate and the output all block-sharded in L1);
- the interleaved-DRAM-only choices (bank runs, bank-local placement, the tail-write policy) must stay gated off for a
  sharded residual / gate where they assume DRAM banks.

**Verifier notes**: no implementation skill covers `memory_layout` placement (`/memory-layouts` is RM / TILE only).
**Mechanism**: the op prompt's rule says to "read and write [every operand] through tensor accessors, as the seed does",
and the op chooses its own split independently of the caller's shard grid. So a core's residual tiles generally live on
other cores, and the accessor read is a real cross-core gather, not a re-read of a local shard. This is the accepted
path for this refinement. The zero-copy fast path (`ttnn.cb_descriptor_from_sharded_tensor` when the caller's shard
equals the chosen per-core region, `residual_rows = block_m` by construction) stays the design's deferred regime row
"Shard-backed zero-copy CBs". Do not pull it in here unless a measured case needs it. Do not use a
`ttnn.to_memory_config` wrapper as a shortcut: it is a second dispatch and violates the one-dispatch rule.

**Done when**: `SUPPORTED["addcmul_memory"]` holds both values; the 9 sharded feature cells pass; the golden suite is
otherwise unchanged (0 loud categories); the interleaved perf-focus cases do not regress.

### [x] Refinement 3 — Speed up PERF FOCUS 1: Qwen-Image 2.1 attention-out wo (4096 × 4096 × 4096, LoFi)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `A (1, 4096, 4096) @ B (4096, 4096)`, broadcast gate `(1, 1, 4096)`, bf16
everywhere, LoFi, fp32 DEST, native config with `packer_l1_acc`, `memory_config = DRAM`, `dtype = bf16`, scalar 1.0
(`attention: PERF FOCUS`) as the mandatory target. Optimize **that exact config**. Phase 0 runs it in **523.6 µs**
(device kernel, BH p300c 11 × 10), against a **322.8 µs** roofline (1.62×) and 719.8 µs for stock. Plan: R1a 10 × 11
rect, one 13 × 12 block per core, 22 K-blocks of 6, `sb = 1 × 4`, `residual_rows = 5` of 13. Every bound points at the
**epilogue tail** (op_design.md perf lamp "Overlap (epilogue tail)"):
- with compute stubbed, the implementer measured 654 → 608 µs: data-movement bound;
- after the last K-block, all 110 cores together move the 33.5 MB output plus the ~8/13 of the residual not prefetched,
  with no compute to hide under. That is about 54 MB, roughly 130 µs at the ~400 GB/s the cost model uses.

Relevant levers are in `ttnn/ttnn/operations/examples/master.md`. They are knob-turns on the surface the planner
exposed, so co-tune them in one pass:
- `residual_rows` vs `block_k`: run S5 before S2 so the whole block's residual lands during the walk, paying for it with
  a narrower K-block (`double_buffer`, `compute_block_size`). `BLOCK_K_FLOOR = 4` already allows it.
- `nb_m = 2` M-blocks: block 0's output and residual hide under block 1's walk, at the cost of B re-delivered once more
  (+33.5 MB).
- `TAIL_NC_PCT` / the residual-stream RISC (`split_reader`, `noc_placement`): the reader serves part of the output tail
  on NoC0 while it also streams the residual.
- The K-walk stagger lamp (`bank_stagger`) is in scope only if a profile shows the walk itself DRAM-bound once the tail
  is hidden.

No SUPPORTED change.

**Done when**: measured device-ns on the flagged Qwen wo config improves (toward the 322.8 µs roofline), its golden
`test_op_loose` precision gate still holds, the golden suite is green, and there is no regression across the
config-spanning guard set (one representative per distinct kernel path × layout × placement: R1a fixed / split lines,
R1b-bank, R1e, R1g, 16-bit DEST, full gate, L1-placed operands).

**Outcome**: 526.0 -> 459.4 µs device kernel (−12.7 %; roofline 322.8, stock 719.8). The walk, not the tail, moved:
the fixed R1a lines serialized each K-block's A round then B round on one reader RISC (walk 385 µs vs 263 compute-only);
widening the split-line gate (`R1A_SPLIT_MIN_RATIO` 0.4, new `R1A_SPLIT_A_LINE_MAX` 5) puts Qwen wo on the split lines
(32 K-blocks of 4, walk 321 µs) and also speeds FLUX.2-dev to_out 378 -> 359, klein to_out 140 -> 121, Qwen w_down
1514 -> 1278. The named tail levers were measured and parked as live knobs: `RESIDUAL_FIRST_K_FLOOR` (S5 before S2;
−1.8 % at `block_k` 3, noise band, the walk loses what the tail gains), `MIN_M_BLOCKS` = 2 (+20 %, B's second
crossing), `TAIL_NC_PCT` (36 stays), `R1A_PREFETCH_RAW_WALK` (flat on the fixed lines). Bottleneck now: the tail, ~135
µs of DRAM-bound output + 8/13 of the residual (~55 MB) after the walk; L1 cannot hold more of R (`cb_partials` fp32
624 KB + split staging). Next: Refinement 5's output-streaming walk, which moves that traffic under the walk.

### [x] Refinement 4 — Speed up PERF FOCUS 2: FLUX.2-dev attention to_out (2048 × 6144 × 3072, HiFi2)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `A (1, 2048, 6144) @ B (6144, 3072)`, broadcast gate `(1, 1, 3072)`, bf16,
HiFi2, fp32 DEST, native config, scalar 1.0 (`attention: PERF FOCUS (2nd)`) as the second mandatory target: the
compute-bound HiFi2 regime. Phase 0 runs it in **377.8 µs** against a **363.1 µs** roofline (1.04×) and 570.8 µs for
stock. Plan: R1a 11 × 10 `rect_t`, one 6 × 10 block, 20 K-blocks of 10, `sb = 2 × 2`, `residual_rows = 6` (the whole
block's residual prefetched). The roofline assumes 70 % of peak, and the same op reaches 0.93× on FLUX.2-dev M = 8192,
so there is headroom to 0.9× or below. It lies in K-walk efficiency, not bytes. Relevant levers in `master.md`:
- `matmul_output_subblock`: a 2 × 2 subblock on a 6 × 10 block (1 × 4 or 4 × 1 area-4 alternatives);
- `compute_block_size`: per-K-block pack / handshake amortization; `block_k` 10 → 16+ where L1 allows;
- operand delivery depth (`trid_double_issue`, the R1a prefetch depth);
- the epilogue's 1-lane DEST window. op_design.md lamp "Epilogue DEST lanes" proposes a 2-slot chain for 2 lanes under
  fp32 half-sync DEST. It is in scope only if the `cmp_epilogue` zone shows it on the critical path.

Gate this on headroom first. If a compute-only ablation (`ABLATE_DEFINES`) shows the walk at its FPU floor, record that
in the changelog and stop. No SUPPORTED change.

**Done when**: measured device-ns on the flagged FLUX.2-dev to_out config improves, its precision gate still holds, the
golden suite is green, and there is no regression across the config-spanning guard set (as in Refinement 3).

**Outcome**: 363.8 -> 332.6 µs device kernel (−8.6 %; roofline 363.1, now 0.92x; stock 570.8). The headroom gate was
open: the walk ran 320 µs against 281 compute-only (FPU floor 273 µs: the 2 × 2 subblock is at 97 % and L1 is full, so
the subblock / `block_k` levers had nothing to win). All the exposed DM was the operand fill (deliveries 0-4), which
competed with the residual prefetch. `RESIDUAL_PREFETCH_FROM` = 5 (no residual row before delivery 5) brought it to
335.4, and `R1A_LINE_STAGGER` (diagonal split-line injectors) to 332.6. Both also speed up every other model call
(klein to_out −13 %, Qwen wo −2.4 %, mid-M guard −19 %), with no guard case slower beyond noise. Parked, correct, measured
null: `TAIL_BANK_ROUTE` (shortest-hop tail writes, 336.8: congestion moved, not removed) and `EPILOGUE_TWO_SLOT` (2-lane
epilogue, 17.9 -> 20.9 µs: the epilogue is SFPU-bound). Bottleneck now: the ~39 µs tail, which is ~30 µs of
congestion-bound output drain plus ~9 µs of SFPU epilogue pacing, and ~10 µs of round-0 DRAM latency in the walk. Next: a
link-load-balanced tail split, a finer first ramp delivery, an FPU gate multiply. Each is ≤ 3 % here, so none was taken
in this refinement.

### [x] Refinement 5 — Speed up PERF FOCUS 1 (round 2): Qwen-Image wo, epilogue overlapped with the walk

**Type**: perf

**Goal**: the same flagged Qwen wo config as Refinement 3, for the structural levers Refinement 3's knob-turns cannot
reach. Measure the remaining gap to the 322.8 µs roofline first. If more than ~15 % of the time after Refinement 3 is
still the trailing output / residual traffic, the candidate is an **output-streaming walk for the K-split region**: the
R1g pattern (op_design.md R1g row: the output and residual stream across the walk) extended to a multi-K-block walk, so
earlier row groups of the block write out while later ones finish. This is a ⭐⭐⭐ T3 restructure (`shared_input_reuse`,
`trid_double_issue`, `split_reader` in `master.md`) and the whole phase. The cheaper deferred regime "row operands on
B's column line" saves only ≤ 2.6 MB here (2 %) and is not worth a phase on its own. If Refinement 3 already closes the
gap to within ~15 % of roofline, record the measured breakdown in the changelog and close this refinement as no-op.
No SUPPORTED change.

**Done when**: measured device-ns on the flagged Qwen wo config improves beyond Refinement 3's result (or the
breakdown shows no structural headroom left, recorded in the changelog), the golden suite is green, bit-identical
repeat calls still hold (`test_regression.py`), and there is no regression across the config-spanning guard set.

**Outcome**: 449.8 -> 430.8 µs device kernel (−4.2 %; Refinement 3 459.4; roofline 322.8, now 1.33x; stock 719.8). The
named structure, the output-streaming walk (`MIN_M_BLOCKS` = 2), measured 535 µs: B's second crossing (167 MB vs 134
of DRAM) puts its floor above the one-block walk's, so it was not built. Ablations showed the 31 % tail is trailing
DRAM bytes (output + 8/13 of R at ~400 GB/s; SFPU epilogue alone 46 µs), so R was moved into the walk.
`STAGE_IN_OUTPUT_CB` aliases the B line's staging into `cb_output_tiles` (+2 residual rows) and
`RESIDUAL_PREFETCH_SPREAD` paces the prefetch so it costs the walk nothing (walk 311 -> 305). Also faster: Qwen w_down
−2.7 %, klein M = 8192 −1.8 %, 16-bit-DEST wo −3.1 %. No guard case regressed. Parked, measured flat:
`RESIDUAL_STREAM_INFLIGHT`, `RESIDUAL_STREAM_EAGER_SERVE`, `TAIL_ROW_NC_PCT`. Bottleneck now: the ~49 MB tail (output
+ 6/13 of R) and ~35 µs of exposed delivery in the walk. The rest of R needs ~144 KB more L1 at `block_k` 4: L1 is full,
and `block_k` 3 makes the walk pack-bound, 357 µs. Next: two-half line turns to halve the staging (about 2 rows, but a
DRAM read on each turn's critical path). Not done because it changes the line stream every split-lines walk shares,
for an estimated ~3 %.

### [x] Refinement 6 — Refuse a per-batch gate the way stock does

**Type**: feature (validation)

**Goal**: stock's own test `tests/ttnn/nightly/unit_tests/operations/experimental/test_minimal_matmul.py::test_fused_ternary_per_batch_gate_refused`
calls the op with A (2, 1, 256, 512), B (512, 1024), a residual (2, 1, 256, 1024) and a gate (2, 1, 1, 1024), and expects
`RuntimeError` matching `fused_ternary_input_b broadcasts over the rows only when every upper dim is 1`. The op refuses
the call before any device work, as it must, but raises `ValueError` with its own text, so this stock test fails when the
op stands in for the stock op (the other 37 stock tests that call it pass). Refuse a per-batch gate with a `RuntimeError`
whose message contains stock's sentence above (keep the op's own explanation after it if useful). Leave every other
refusal as it is. The translated test (`test_translated.py`) accepts `ValueError` or `RuntimeError` and keeps passing.
No SUPPORTED change.

**Done when**: that stock test passes with the op in place of `ttnn.experimental.dit_minimal_matmul_addcmul_fused`
(monkeypatch the attribute in a unit test of the op's own that calls the stock test's exact operands and the
`expect_error`-style check: `pytest.raises(RuntimeError, match="fused_ternary_input_b broadcasts over the rows only when every upper dim is 1")`),
the translated refusal test still passes, and the golden suite is green.

### [x] Refinement 7 — Wan2.2 self-attention to_out: at or below stock's device time

**Type**: perf

**Goal**: the two Wan2.2 LOOSE_CASES, A (1, 1, 16384, 5120) and A (1, 1, 37824, 5120) @ B (5120, 2560) + bias (1, 2560),
broadcast gate (1, 1, 1, 2560), residual (1, 1, M, 2560), bf16, HiFi2, `math_approx_mode=True`, fp32 DEST, packer_l1_acc,
the model's native config, scalar 1.0, are the largest per-step time of every model call of this op (40 calls per
denoising step), and they are the only model calls where the op is slower than stock. Same-process A/B of this run's
final op against stock (stock called with the model's own config: M8 / K8 / N8 blocks, 2 x 2 subblocks, the 11 x 10
grid), chips 0 and 1, 6 processes, 12 launches each, median of launches 2-12:

| Case | op (us) | stock (us) | roofline (us) |
|---|---|---|---|
| Wan2.2 480p, M = 16384 | 1888 (1879-1892) | 1748 (1747-1834) | 2017 |
| Wan2.2 720p, M = 37824 | 4174 (4169-4184) | 4717 median, 3968 best (3968-5112) | 4658 |

Stock's time varies between processes; the op's does not. Stock's best runs reach about 81 % of the HiFi2 peak on these
shapes, the op about 75 %. The suite's `achievable_ns` for the 720p case (5.03 ms) is a slow stock measurement: use the
table above. Target: at or below **1748 us** (480p) and **3968 us** (720p).

These are long-M, compute-bound walks (K = 160 tiles, N = 80 tiles; 512 and 1182 tile rows), the same regime as
FLUX.2-dev M = 8192 (op 1253 us, stock 1486 us), where the op already wins. Start with the measured breakdown on both
Wan cases: walk vs tail, a compute-only ablation of the walk (`ABLATE_DEFINES`), cores used, block and subblock shape,
K-block count, operand bytes per core per K-block, and how many times B crosses the NoC. Compare with what stock's plan
implies for the same call (8 x 8 output blocks of 2 x 2 subblocks over all 110 cores, K blocks of 8). Find what keeps the
op's FPU below ~81 % (pack / handshake overhead per K-block, subblock shape, operand delivery exposure, the bias / gate
epilogue, the 4-D folding) and fix that. No SUPPORTED change.

**Done when**: measured device-ns on both Wan cases at or below the targets above, or the breakdown shows the op at its
FPU floor for this shape (record the numbers in the changelog); the precision gate holds; the golden suite is green;
bit-identical repeat calls still hold (`test_regression.py`); and no other LOOSE_CASE is slower beyond noise than its
current time: FLUX.2-dev to_out 314 / 99 / 1253 us (M 2048 / 256 / 8192), FLUX.2-klein 100 / 46 / 380 us, Qwen-Image
wo 404 us and w_down 1205 us.

**Outcome**: Wan2.2 480p 1888 -> 1721 µs (target 1748; runs 1718-1727) and 720p 4207-4224 -> 3840 µs (target 3968),
device kernel time, PCC 0.99999, repeat calls bit-identical. The FPU was not the limit: the compute-only walk is at
~94 % of the HiFi2 floor. Every block's epilogue waited on DRAM: two 24-row (480p) or six 18-row (720p) M-blocks left
room for only 5 or 3 residual rows and a 2-row output CB, and all 110 cores finish a block together (output writes
stubbed: 1819 -> 1610 µs). `OVERLAP_EPILOGUE` re-blocks a multi-M-block raw walk on the chosen split so each block holds
its whole residual and output (four or nine 12-row blocks at block_k 7). `block_m` comes from `_overlap_estimate`,
which keeps FLUX.2-dev M = 8192 and Qwen w_down on their solved plans. Every other LOOSE case and guard path is
unchanged. Measured null, parked: pacing the drain (`OUT_PACE_SHARE`). The output drain still costs the next walk
~43 µs, because its traffic, not its timing, interferes. Left on 480p: that ~43 µs, one padded row (~30 µs; needs a
ragged last M-block in all three kernels, not attempted since the target was met), the last block's ~38 µs output tail,
and ~27 µs of block-0 operand DM.
