# Operation Requirements: aten_softmax

## Definition
- **Formula**: for each row r (the elements of x sharing every index but `dim`), with m = max_r x:
  - softmax: `out = exp(x − m) / Σ_r exp(x − m)`
  - safe_softmax: the same, and `0` for every element of a row whose elements are all −inf
  - log_softmax: `out = (x − m) − log Σ_r exp(x − m)`

  x − m, exp, the sums, 1/sum and log are float32 in DEST on the vector unit. A bfloat16 x is computed in float32
  and rounded once, to nearest even, at pack.
- **PyTorch Reference**:
  ```python
  def ref(x, dim, mode):
      xd = x.to(torch.float64)
      r = {"softmax": lambda: torch._softmax(xd, dim, False),
           "safe_softmax": lambda: torch._safe_softmax(xd, dim),
           "log_softmax": lambda: torch._log_softmax(xd, dim, False)}[mode]()
      return r.to(x.dtype)
  ```
- **Import Path**: `from ttnn.operations.aten_softmax import aten_softmax`
- **Function Signature**:
  ```python
  aten_softmax(
      x: ttnn.Tensor,            # float32 | bfloat16, TILE, interleaved DRAM or L1
      dim: int,                  # -rank <= dim < rank
      *,
      mode: str = "softmax",     # "softmax" | "safe_softmax" | "log_softmax"
      half_to_float: bool = False,               # True is INVALID (ValueError)
      memory_config: ttnn.MemoryConfig = None,   # output placement, default DRAM interleaved
  ) -> ttnn.Tensor               # x's shape and dtype, TILE, a new buffer
  ```
  The signature is fixed by the prompt, and its Rules mandate float32 math. `compute_kernel_config` is therefore
  **not** a parameter: the compute config stays fixed at HiFi4, `fp32_dest_acc_en=True`, `math_approx_mode=False`.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

Queue shape: generality refinements R1, R2, R4, R5; perf refinements R3, R6, R7 (one perf refinement after every
two generality ones; all perf once generality is exhausted).

- **Perf target:** no `LOOSE_CASES` entry is perf-flagged. The perf target is the one the prompt's Performance
  section names: Qwen3-0.6B prefill attention softmax at (1,16,128,128) and (1,16,128,1024).
  - float32 safe_softmax (SDPA's call) and softmax: targets ≤ 8 µs and ≤ 49 µs.
  - bfloat16: ≤ 8 µs at (1,16,128,128), with float32 math.
- **Anchor:** R1 lands that whole contract. R2 then takes the hardest remaining generality item.

### [x] Phase 0 — Core Implementation

- **SUPPORTED mode**: [softmax]
- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED half_to_float**: [False]
- **SUPPORTED shape-derived axes**: dim_kind=[last], alignment=[tile_aligned], row_length=[short]
- **Regime**: `last_resident`. A block is `block_tile_rows` whole tile rows, resident in L1 across max → exp → sum →
  emit. x crosses DRAM once and out once.
- **Cores**: full grid. The `tile_row` split is `split_work_to_cores(row_wise=True)` over 11×10 and uses
  `min(total_tile_rows, 110)` cores.
- **Compute config**: hard-coded HiFi4, `fp32_dest_acc_en=True`, `math_approx_mode=False`, `UnpackToDestFp32` on
  every float32 CB.
- **Golden baseline**: 6 / 51 cells passing (6 supported_pass, 33 xfail_expected, 12 invalid_skipped, 0 loud), per
  the verifier CLI.

### [x] Refinement 1 — safe_softmax / log_softmax modes + bfloat16 on `last_resident`

**Goal**: add `"safe_softmax"` and `"log_softmax"` to `SUPPORTED["mode"]` and `ttnn.bfloat16` to
`SUPPORTED["dtype"]`, on the existing `last_resident` regime (dim_kind last, tile_aligned, short).

Modes are selected by the compile-time `mode_id` (op_design.md → Block Operation Realization rows 2–5):

- **safe_softmax**: clamp post-ops: max → `[-FLT_MAX, FLT_MAX]`, sum → `[1, FLT_MAX]`. An all −inf row then gives
  exactly 0.
- **log_softmax**:
  - a `log_tile` post-op on the sum;
  - an emit of `(x − bcast max) − bcast log-sum` read from `cb_input_tiles`;
  - `cb_input_tiles` and `cb_row_max` held through `emit_block`;
  - `cb_exp_tiles` popped by the sum.

bfloat16:

- dtype-driven `cb_input_tiles` / `cb_output_tiles` formats;
- the `cb_input_tiles` unpack mode `Default` (SrcA is lossless for bf16);
- intermediates stay Float32 pages;
- the bf16 MAX takes the FPU path with the existing 1.0 scaler;
- one round-to-nearest-even at pack into the bf16 output.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:

- **Anchor for perf Refinement 3.** This refinement lands the prefill perf contract in full: f32 safe_softmax, f32
  softmax and bf16 at (1,16,128,128) / (1,16,128,1024).
- **Knob-turns only:** the `mode_id` CT arg and the CB format derived from dtype. No new regime.
- **Skill scope:** the skill's `compute_kernel_config` exposure step does **not** apply. The signature is fixed, and
  the Rules mandate float32 DEST and HiFi4.
- **Keep Phase 0's performance bar:** no extra passes and no per-tile handshakes. Under bf16,
  `per_tile_row_bytes` shrinks, so re-derive `block_tile_rows` through `last_resident_blocking()` and add no new
  literals.
- **log_softmax pop timing:** it holds `cb_input_tiles` through the emit, so it loses the reader's next-block
  prefetch at `X_DEPTH = 1`. That is expected; record it in `l1_ledger.md` along with the bf16 page formats.
- **bf16 gate:** it needs ≥ 99% of elements exactly equal to the float32 result rounded once. Verify that the
  packer rounds rather than truncates.
- **Mode ids:** pass them to the kernel from the host's single `MODE_ID` table. Today the kernel restates
  `MODE_SOFTMAX = 0`.

**Done when**: the 14 R1 cells pass, Phase 0's cells still pass, and the acceptance and precision-baseline tests
are extended to the new modes and dtype. The 14 cells:

- cartesian `(1,16,128,128)`: safe and log in f32; softmax, safe and log in bf16.
- loose `(1,16,128,1024)`: safe_softmax f32 and softmax bf16.
- test_regression's aligned items:
  - large: log f32, softmax bf16;
  - masked rows 64×64: safe in f32 and bf16;
  - causal 64×64: safe and log in f32;
  - ties: log f32.

### [x] Refinement 2 — Long rows: row split across a core group with one (max, sum) exchange, segments streamed when they do not fit

**Goal**: add `"long"` to `SUPPORTED["row_length"]` (dim_kind last) through the design's deferred `last_split_row`
and `last_streaming` regimes.

- **Split:** each long tile row goes to G = `max(1, min(row_tiles, num_cores // total_tile_rows))` consecutive cores.
- **Per core:** compute `m_j` and `s_j = Σ exp(x − m_j)` over the core's segment.
- **Root:** gather the `(G−1)·2` stat tiles, then form `M = max m_j` and `S = Σ s_j·exp(m_j − M)`.
- **Broadcast back:** multicast `(M, 1/S or log S)` to the group.
- **Emit:** `exp(x − m_j)·exp(m_j − M)/S`, a single exchange (op_design.md → Stall-shadow).
- **Streamed segments:** when `ceil(row_tiles / G) > LONG_ROW_TILES`, the core streams its segment instead: an
  online max/sum pass over chunks (a `chunk_tiles` knob), then a second read for the emit.
- **Shared block op:** build the missing `fold_tiles_elementwise<MAX|SUM>` (one DEST accumulator tile, SFPU binary
  max/add, one within-tile finalize per tile row). The online stats need it, and R4 and R7 reuse it.
- **L1 bound:** per-core L1 must be closed-form in the block knobs for any row length.

**Verifier notes**:

- **Why it stands alone:** this is a scheme-change (cross-core combine on a dependent axis plus a streaming
  rewrite), so it gets its own refinement. It is the hardest remaining generality item, so it goes before R4 / R5,
  which extend it.
- **Topology** (no skill covers it):
  - The gather is a NoC write plus a semaphore increment into the root's `cb_stats_gather`. Allocate that CB at the
    same address on every group core (push needs a symmetric address).
  - The root folds the stats, then a 1-D multicast sends the 2 stat tiles to the G−1 members through the mcast
    helper (`ttnn.Mcast` + `McastArgs` sender/receiver), not raw `noc_async_write_multicast` + semaphores.
  - Catalog: `tensix_all_reduce` (root reduce + one multicast for a tiny payload on a 1-D line, robust to ragged
    splits) and `width_split`.
- **Numerics:**
  - Clamp `m_j` at −FLT_MAX, so an all −inf segment (causal or static-cache masks) never evaluates −inf − (−inf).
  - Accumulate the sum in several float32 partials, so the error grows like √(n/4096) (prompt, R5).
- **Don't reuse the reduce helper's SFPU MAX reload** (`reload_accumulator_if_needed`): it reloads a
  col-0-masked tile (implementer breadcrumb).
- **Performance bar:** the split itself is the grid fill for 1–16-tile-row cells. A single-core streaming fallback
  for (1,151936) or (32,32000) does not meet the performance-conformance bar.
- **Scope limits:**
  - Pin each regime in the tests, with the op_design.md shapes or a private `_select_regime` override.
  - Leave `last_resident`'s short-row predicate unchanged; widening it is R6.
- **Golden cells:** two of the three long-row cells are non_aligned (H = 1) and turn on in R5. Test their aligned
  analogs here.

**Done when**:

- The loose cell `(32,32000)` log_softmax f32 passes.
- Aligned analogs pass in the op's unit tests, in f32 and bf16, with each regime pinned:
  - `(32,151936)` softmax: split, resident segment;
  - `(1,16,32,32768)` safe_softmax: split, streamed segment.
- The per-core L1 total is asserted bounded.
- `last_resident` device-ns does not regress on the Phase 0 / R1 guard set.

**Result** (R2, generality — recorded for the perf rounds): all four Done-when items met. Device-ns, Blackhole p150b:
split (32,32000) log f32 65.3 µs (110 cores); (32,151936) softmax 223.9 µs f32 / 161.5 µs bf16 (110 cores); streamed
(1,16,32,32768) safe 712.6 µs f32 / 650.5 µs bf16 (96 cores, chunk 32). Every long-row shape is compute-bound (TRISC
≈ wall); the split shapes also serialize read → compute → write per core (R7's chunked-fold overlap lamp applies).
last_resident guard set unchanged (15.87 / 105.60 / 307.63 / 438.49 µs).

### [x] Refinement 3 — Speed up the Qwen3 prefill (vector-unit-bound compute)

**Type**: perf

**Goal**: Phase 0 is vector-unit-bound at the prefill.

- The math thread runs for about the whole kernel.
- `shifted_exp_block` is 62% of compute: the exact float32 exp costs about 1.1 µs/tile/core, roughly 1.5 µs/tile
  for the whole chain.
- Current: (1,16,128,128) f32 15.74 µs against a ≤ 8 µs target; (1,16,128,1024) f32 105.3 µs against ≤ 49 µs.

Speed up those two shapes in f32 safe_softmax and softmax, and measure bf16 at both (target ≤ 8 µs at
(1,16,128,128)). No SUPPORTED change.

Compute-side levers (op_design.md perf lamps; `ttnn/ttnn/operations/examples/master.md`: `compute_fusion`,
`compute_block_size` reconfig ablation, `sfpu_tile_scope`, `reduce_block`):

- a cheaper float32 exp, accurate to ≤ ~1e-6 relative over [−103, 0] (inputs are always ≤ 0 after the max shift);
- fold the sum into the exp pass, accumulating exp into a fold accumulator as it is packed, so `cb_exp_tiles` is
  not re-unpacked for the sum;
- `ReduceDataFormatReconfigMode::NONE` where the formats provably match;
- column-0-scoped SFPU on the stats post-ops.

**Done when**:

- Measured device-ns improves on (1,16,128,128) and (1,16,128,1024) f32 safe_softmax and softmax, toward ≤ 8 µs and
  ≤ 49 µs.
- The Rules' MUST holds: exp no worse than about 1e-6 relative. The re-run precision baseline stays within the
  float32 rtol of 4e-6; report it.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per kernel path × dtype × mode. That means
  `last_resident` in f32 and bf16 × softmax / safe / log, R2's resident-segment and streamed-segment split paths,
  and the multi-block (7040,2048).

**Outcome**:
- **Measured** (Blackhole p150b, device ns, median of 3):

  | Shape | Mode / dtype | Before | After |
  |---|---|---|---|
  | (1,16,128,128) | f32 softmax | 15.77 µs | 12.07 µs |
  | (1,16,128,128) | f32 safe | 16.65 µs | 12.27 µs |
  | (1,16,128,128) | bf16 | 12.42 µs | 8.96 µs |
  | (1,16,128,1024) | f32 softmax | 106.06 µs | 76.66 µs |
  | (1,16,128,1024) | f32 safe | 106.09 µs | 76.77 µs |
  | (1,16,128,1024) | bf16 | 81.29 µs | 52.35 µs |

  Every guard got faster ((7040,2048) 438.5 → 337.5 µs; streamed f32 712.6 → 628.1 µs).
- **Levers, all kept:**
  - fused float32 shifted exp, device max relative error 3.2e-7;
  - sum folded into the exp pass via packer L1 accumulation;
  - emit block op;
  - column-0 stats post-ops;
  - reconfig NONE on the post-exp sum (within noise).
- **Precision:** max relative error 1.56e-6 against the f32 rtol of 4e-6.
- **Targets** (≤ 8 / ≤ 49 µs): not met.
- **Bound now** at (1,16,128,1024): the exp pass is 28.4 µs, of which its SFPU pass is 22.9 µs (≈30 cycles per SFPU
  row; per-row dependency stalls). The DRAM read wait before the max fold (≈16 µs) and the write tail (≈14 µs) are now
  as large as the exp.
- **Next:** R7's chunked max fold and writer overlap, and R6's occupancy (64/110 cores). On compute, a hand-scheduled
  SFPLOADMACRO / replay exp pipeline. Not done here: high effort and risk for ≈30 % of one phase.

### [x] Refinement 4 — Other dims: `second_last` and `outer`

**Goal**: add `"second_last"` and `"outer"` to `SUPPORTED["dim_kind"]` through native regimes:

- **`second_last_resident`:** REDUCE_COL on the Accurate SFPU path, Row broadcast, `(col_batch, tile_col)` work
  units.
- **`outer_resident`:** R2's `fold_tiles_elementwise` across `n` whole tiles at stride `inner_tiles`, no broadcast,
  `(pre, inner_tile)` work units.
- **Long variants:** `second_last_streaming` and `outer_streaming`, reusing R2's online-stats streaming, so that
  `row_length = long` stays honest for every dim_kind.

Independent units are spread over the full grid, and each regime's block extent (`block_tile_cols`,
`block_inner_tiles`) is a tunable knob: the coarsest that fits, from one derivation.

**Implementation skill**: /interleaved-parallel

**Verifier notes**:

- **Classification:** new loop nests (the design classes each kind as a scheme-change, with no cross-core
  dependency). The skill covers only the per-regime unit split and runtime-arg wiring; the regimes are the work.
- **Ordering:** after R2, so the fold op and the streaming structure exist and each new kind extends them once.
  Before R5, so non_aligned masking lands once across every regime.
- **No transpose:** the design rejected `transpose_to_last`, because a matrix-unit transpose truncates float32 to
  tf32.
- **Guard:** `last_resident` must not slow down.
- **Partial tick:** if a new kind's long variant is out of reach, ship `[~]` with an `EXCLUSIONS` entry
  `{"dim_kind": <kind>, "row_length": "long"}` and file Refinement 4b. Never let it OOM.

**Done when**:

- The aligned loose cells pass: `(2,128,64)` dim 1 f32 softmax and `(2,8,32,64)` dim 1 f32 safe_softmax.
- The op's unit tests cover second_last and outer × {softmax, safe, log} × {f32, bf16} on aligned shapes, plus one
  long case per kind: e.g. `(8192,64)` dim 0 (a 256-tile column) and `(200,32,32)` dim 0 (n = 200).
- No device-ns regression on the last-dim guard set.

**Result** (R4, generality — recorded for the perf rounds): all Done-when items met.
- **Golden:** the two aligned loose cells pass, `(2,128,64)` dim 1 f32 softmax and `(2,8,32,64)` dim 1 f32 safe_softmax.
  The two non_aligned R4 cells stay xfail until R5.
- **Unit tests:** `test_aten_softmax_other_dims.py`, 130 items. They cover both kinds × 3 modes × 2 dtypes, resident and
  streamed (natural long cases `(8192,64)` dim 0 and `(200,32,32)` dim 0, plus forced streaming with tail chunks and
  ragged multi-line blocks), all −inf / ±3e4 rows, the L1 bound for lines of up to 2^16 tiles, and program-cache hits
  across runtime-only stride changes.
- **Device-ns** (Blackhole p150b, one fresh run each):

  | Shape | Regime | Cores | Time |
  |---|---|---|---|
  | second_last `(1,16,1024,128)` dim −2 f32 softmax | resident | 64 | 75.4 µs (the last-dim twin `(1,16,128,1024)` 77.4 µs) |
  | outer `(32,16,128,32)` dim 0 f32 softmax | resident | 64 | 73.5 µs |
  | second_last `(8,256,2048)` dim 1 f32 | resident, `block_lines` 5 | 110 | 110.0 µs |
  | `(8192,64)` dim 0 f32 | streamed | 2 | 599.6 µs |
  | `(200,32,32)` dim 0 safe f32 | streamed | 1 | 461.8 µs |

- **Bound:** the streamed shapes are occupancy-bound. They have only 1–2 lines, and a line is never split across cores.
  The lever is a column twin of `last_split_row`, a cross-core (max, sum) exchange along the row (R6's under-filled
  check).
- **Last-dim guard** (unchanged): 11.73 / 77.44 / 180.06 / 338.13 µs.

### [x] Refinement 5 — `non_aligned` across every regime

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]` for every built regime: `last_resident`, R2's
split/streamed rows, and R4's second_last and outer.

- **Reader:** writes −inf (Float32 `0xFF800000`, Float16_b `0xFF80`) into the along-dim padding of each partial tile
  in L1 before the push:
  - last: columns ≥ W of the last tile column;
  - second_last: rows ≥ H of each image's last tile row;
  - outer: nothing along dim.
- **Writer:** zero-fills the output tile's padding (rows ≥ H, columns ≥ W) in L1 before its DRAM write.
- **Rank 1:** `(W,)` is one `(1, W)` tile row.
- **Compute:** identical for aligned and non_aligned.

**Implementation skill**: /memory-layouts

**Verifier notes**:

- **Ordering:** a knob-turn (dataflow only), placed last among generality so it is applied once to every regime's
  reader and writer.
- **Rules (MUST):**
  - mask padding out of every max and sum along dim;
  - zeros in the output padding;
  - `NaN * 0 = NaN`, so use fill or select, never a multiplied mask.
- **No partial scaler:** don't use `ReducePartialScaler`, because the SFPU reduce path never reads the scaler.
- **No wrappers:** no `ttnn.fill_implicit_tile_padding` / `to_layout` around the op; this must be native in-kernel.
- **Cost:** decode shapes (1,16,1,S) are ≤ 32 tiles (golden only under `perf_rules.txt`). Still, touch only the
  partial tiles: the same readers run the aligned prefill, so guard its device-ns.

**Done when**: all 16 non_aligned cells pass and the golden suite is fully green (0 `xfail_expected`), with no
device-ns regression on the aligned guard set. The 16 cells:

- cartesian `(1,16,1,46)`: 3 modes × 2 dtypes.
- loose:
  - `(1,16,15,15)` safe f32;
  - `(100,)` dim 0 f32;
  - `(32,1000)` log bf16;
  - `(4,50,33)` dim −2 log bf16;
  - `(3,5,20)` dim 0 bf16;
  - `(1,151936)` f32;
  - `(1,16,1,32768)` safe f32.
- regression:
  - masked rows 15×46, safe f32;
  - causal `(1,16,1,128)` kv 46, safe f32;
  - ties 46, bf16.

**Result** (R5, generality — recorded for the perf rounds): all Done-when items met.
- **Golden:** all 16 non_aligned cells pass; the suite has no `xfail_expected` left (51 = 39 passing + 12 INVALID
  skips). Accuracy: float32 max error ≤ 0.22 of the bound (PCC 1.0, relative RMS ≤ 1.3e-7); bfloat16 exact (every
  element equals the float32 result rounded once).
- **How:** dataflow only, compute unchanged. Reader: −inf into the along-dim padding of each partial tile's valid lines.
  Writer: zeroes the output padding in the CB slot. `pad_rows` / `pad_cols` are compile-time, so aligned builds compile
  it out; the extents are common runtime args, so shapes that differ only in them share a program.
- **Device-ns** (Blackhole p150b, non_aligned vs its aligned twin of the same tile count):

  | Shape | non_aligned | aligned twin | Overhead |
  |---|---|---|---|
  | (1,151936) f32 | 178.5 µs | 176.8 µs | +1.0 % (was +5.9 % before the zero-source scratch) |
  | (1,16,120,1000) f32 | 79.1 µs | 77.5 µs | +2.1 % (was +5.6 % before the trid-scoped partial-tile mask) |
  | (1,16,120,1000) bf16 | 53.9 µs | 52.2 µs | +3.1 % |
  | (1,16,1,32768) safe f32 | 624.5 µs | 626.1 µs | within noise |

- **Aligned guard:** no regression. Same-session A/B against R4, median of 3, the (1,16,128,{128,1024}) prefill set:
  12.06 / 12.41 / 9.13 / 76.95 / 76.88 / 52.29 µs against 12.20 / 12.48 / 9.03 / 77.68 / 77.46 / 52.39. (2,32,4096)
  180.2, (7040,2048) 338.2, and the long-row and column guards are unchanged.
- **Remaining overhead:** the writer's padding work for a batch runs serially between its wait and its DRAM writes, on
  the tail. Overlapping one batch's zeroing with the previous batch's writes is the next lever, if non-aligned prefill
  shapes become a perf target.

### [x] Refinement 6 — Fill the idle grid on short rows (occupancy)

**Type**: perf

**Goal**: `last_resident` uses `min(total_tile_rows, 110)` cores.

- `(2,32,4096)` f32 softmax (256 tiles) runs on 2 cores: 307.7 µs against a 4.1–4.7 µs DRAM floor, about 65×.
- The prefill `(1,16,128,S)` uses 64 of 110 cores.

Widen R2's `last_split_row` to short rows on an under-filled grid. That is one predicate line in `_select_regime`,
chosen by measurement. Where an integer G cannot lower the per-core bound (64 tile rows on 110 cores), use a ragged
segment balance (op_design.md → Traffic ranking). Check R4's regimes on under-filled shapes the same way.

Relevant patterns in `ttnn/ttnn/operations/examples/master.md`: `width_split`, `tensix_all_reduce` (ragged splits,
root reduce + one multicast), `noc_placement`. This is one T3 lever, a whole phase. No SUPPORTED change.

**Done when**:

- Measured device-ns improves on `(2,32,4096)` f32 softmax.
- On the prefill `(1,16,128,1024)` f32 safe_softmax, the split is either a measured win or recorded as not one,
  with `last_resident` kept there.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per kernel path × dtype × mode, with
  every regime pinned.

**Outcome**: last_split_row now serves under-filled short rows (one-row split where G = cores // tile_rows ≥ 2, else a
ragged split of K rows per G-core group with ≤ 2 row pieces per core and an elementwise root combine; the fewest rows
per group, gated by measured break-evens). Measured (device ns, Blackhole p150b): (2,32,4096) f32 softmax 180.1 →
20.0 µs (2 → 110 cores; bf16 153.3 → 16.5); prefill (1,16,128,1024) f32 safe_softmax 75.8 → 67.9 µs, softmax 76.0
→ 68.8, bf16 52.0 → 48.0, log f32 80.2 → 68.8 — the split IS a measured win there (2 rows / 3 cores, 96 cores),
last_resident kept for the prefill-128 and every shape below the break-even; golden green, guard set unchanged.
Bottleneck now: (2,32,4096) is exchange-bound (≈ 8 µs of a 20 µs kernel: the gather waits for the slowest member's
DRAM read, then the root's REDUCE_COL combine ≈ 4 µs, multicast + factor ≈ 2.5 µs) against a 4.1–4.7 µs DRAM floor;
the prefill is DRAM-phase-bound (reads land over 1.7–23 µs before the stats, the writes leave after the
rendezvous) — larger groups (fewer tiles per core) measured slower for that reason. Next: a one-DEST-window one-row
combine like the ragged one (≈ −3 µs on small splits, lowering the break-even), and R7's read / compute / write
overlap, which now applies to the split regimes too. R4's under-filled column shapes ((8192,64) dim 0 on 2 cores,
(200,32,32) dim 0 on 1) were checked and left: they need a column twin of the exchange (outer's whole-tile stats can
reuse `combine_piece_stats` and the whole-tile multicast) — a new exchange in the column kernels, outside this
refinement's dim-last scope.

### [x] Refinement 7 — Overlap data movement with compute on the prefill and multi-block shapes

**Type**: perf

**Goal**: once R3 has cut the compute, the data-movement phases are next. At (1,16,128,1024):

- the max fold waits for the whole 128 KiB block before starting (about 16 µs, 15% of Phase 0);
- every core emits at once, so 16 MiB leaves in the last ~25 µs.

Levers (op_design.md perf lamps; `master.md`: `double_buffer`, `trid_double_issue`, `bank_stagger`,
`compute_block_size`):

- **Chunked max fold:** the reader pushes in read-batches, and the max folds each batch as it lands (R2's
  `fold_tiles_elementwise` with a cumulative wait).
- **Co-tune `block_tile_rows` with `X_DEPTH`:** size against the real L1 budget (1,531,520 B) instead of the
  1,056,768 B `RESIDENT_BLOCK_BYTES` cap.
  - Example: (7040,2048) has 2 rows per core, so compare one block of 2 against two blocks of 1 with prefetch.
  - `X_DEPTH = 2` only where it fits: not at `row_tiles = 128` f32, which needs 1,581,056 B.
- **Bank stagger:** at `row_tiles = 32`, every core's read walk starts on the same bank.
- **Writer batch:** try 16.

These are several T2 levers in one phase. No SUPPORTED change.

**Done when**:

- Measured device-ns improves on (1,16,128,1024) f32 safe_softmax and on the multi-block (7040,2048) f32.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per kernel path × dtype × mode × regime.

**Outcome**: Device ns, Blackhole p150b, same-session A/B, median of 3:

| Shape | Before | After | Change |
|---|---|---|---|
| (7040,2048) f32 | 339.0 µs | 319.7 µs | −5.7 % |
| (1,16,128,1024) f32 safe_softmax | 69.5 µs | 67.5 µs | −2.9 % |
| (7040,2048) log f32 (guard) | 366.1 µs | 333.3 µs | −9 % |
| (7040,2048) bf16 (guard) | 231.7 µs | 210.9 µs | −9 % |
| (32,151936) f32 (guard) | 176.3 µs | 164.9 µs | −6.4 % |

Every other path is within noise (columns, streamed, non-aligned, prefill-128 / bf16).

- **Levers kept:**
  - `x_depth` 2 co-tuned with `block_tile_rows` against the real 1,531,520 B L1 budget. Two prefetched 1-row blocks
    beat one 2-row block (331.4 vs 348.6 µs).
  - Chunked max fold on arrival: a trid-batched reader plus `fold_rows_max_as_landed`, for rows of ≥ 2 batches.
  - Read responses over both NoCs where the end waits for the last arrival: multi-block last_resident and the one-row
    split. Not for one-block or ragged cores, where it measured slower, and never with output padding.
- **Measured null, not kept:** bank stagger, writer batch 16 / deeper output ring, read window / batch size, and
  writes split over both NoCs.
- **Bound now:**
  - (7040,2048) is ~10 % above its 290 µs DM floor. The last core's data still lands late and ~170 µs of compute
    follows it.
  - The prefill is the first emit (~34 µs, dominated by the 20 µs exp pass and the 6.5 µs exchange) plus a
    DRAM-write-bound drain of ~29 µs (≈ 285 GB/s).
- **Next and why not here:** compute-side levers are outside this overlap refinement — the exp SFPU pipeline and a
  cheaper exchange. A per-chunk deferred-normalization exp on arrival was estimated at ≤ 4 µs: the drain still
  starts at the earliest group's emit.
