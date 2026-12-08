# Operation Requirements: aten_gather

## Definition
- **Formula** (`d` = `dim` canonicalized to `[0, rank)`; `clamp(v) = min(max(v, 0), x.size(d) - 1)` addresses memory
  only — an out-of-range entry gives unspecified values, never an out-of-buffer access):
  - `embedding`: `out[i_0..i_{n-1}, :] = x[clamp(index[i_0..i_{n-1}]), :]` (x is a 2-D table, `d = 0`)
  - `index_select`: `out[..., k, ...] = x[..., clamp(index[k]), ...]` (k at position `d`; 1-D index)
  - `gather`: `out[i_0..i_{n-1}] = x[i_0, .., clamp(index[i_0..i_{n-1}]), .., i_{n-1}]` (index at position `d`;
    `index.size(k) <= x.size(k)` for `k != d`)
  - bit-exact in every dtype (a bfloat16 NaN may come out as any NaN); output tile padding is zeros.
- **PyTorch Reference**: `eval/golden_tests/aten_gather/helpers.py::pytorch_aten_gather` —
  `torch.gather(x, dim, idx)` / `torch.index_select(x, dim, idx)` / `torch.nn.functional.embedding(idx, x)` with
  `idx = index.to(torch.int64)`.
- **Import Path**: `from ttnn.operations.aten_gather import aten_gather`
- **Function Signature**:
  `aten_gather(x: ttnn.Tensor, dim: int, index: ttnn.Tensor, *, mode: str, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`
  (x: bfloat16 | float32 | int32, TILE, interleaved; index: int32, TILE, interleaved; mode: `"gather"` |
  `"index_select"` | `"embedding"`; output: the mode's shape, x's dtype, TILE, `memory_config` (DRAM interleaved
  default), always a new buffer; one native program per call).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue-wide rules (from `eval/prompts/aten_gather.txt` — every refinement inherits them)**: one native program per
> call (no other ttnn op from Python, no host round trip); x read as stored (TILE, interleaved, never untilized /
> transposed / copied); bits never through the unpacker / packer / DEST (no compute kernel that changes bits —
> float32 never through a 19-bit source register, int32 never through float32); zeros in every output tile-padding
> element; x's tile padding never reaches the output and the index's tile padding is never used as an index; every
> entry clamped to `[0, x.size(d) - 1]` before it forms an address; index values never in CT args (a second call with
> the same shapes / dtypes / memory_config hits the program cache); one rectangle of cores per launch (per-core work in
> RT args); a new regime is a compile-time variant chosen by `select_variant` from the tags, never a per-tile runtime
> branch, and **a slower path added for a rarer cell MUST NOT slow down a path that already passes** (guard: the
> Phase 0 perf cells — Qwen3 decode / prefill, OPT positions, RoBERTa — stay within the ~2–3 % noise band).

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE] (== TARGET; ROW_MAJOR is a support refusal)
- **SUPPORTED shape-derived axes**: alignment = [tile_aligned]
- **SUPPORTED op-specific axes**: mode = [embedding], dim_kind = [rows], index_rows = [one]
- **Regime**: `row_gather` (reader NCRISC/NoC0 + writer BRISC/NoC1, no compute kernel): one 544-B span read per
  (output row, table tile) landed 64-B congruent, face-row moves by self-aimed NoC reads, whole-tile writes.
- **Cores**: one rectangle of `min(N_out_tiles, 110)` cores (`core_rectangle`, `split_work_to_cores(row_wise=True)`,
  bottom-up walk) — 8×4 decode … 11×10 prefill / OPT.
- **Compute config**: none (pure data movement; no compute kernel, no `compute_kernel_config`).
- **Golden baseline** (verifier CLI): 8 supported_pass / 36 xfail_expected / 0 supported_fail / 0 xpass_drift /
  0 xfail_wrong_mode; 1 `no_axes_found` = `test_invalid_call_raises_value_error`, a harness L1-capture error on a
  test that correctly dispatches nothing (passes standalone; see verification_report.md).
- **Perf at Phase 0** (Blackhole p150b): decode 2.0–2.1 µs device / 2.80 µs per call in a trace (gates ≤ 3 / ≤ 4 µs:
  met); prefill 13.4–14.1 µs device / 14.05 µs per call in a trace (gate ≤ 12.7 µs: **not met**); OPT positions
  185–199 µs (request floor ≈ 182 µs); RoBERTa 5.5 µs.

### [x] Refinement 1 — index_select on every dim + ids of several rows

**Goal**: add `"index_select"` to `SUPPORTED["mode"]`, `"cols"` and `"outer"` to `SUPPORTED["dim_kind"]`, and
`"many"` to `SUPPORTED["index_rows"]` (bfloat16, tile_aligned). Three compile-time regimes from `op_design.md`'s regime
table, each a separate reader kind selected by `select_variant`:
- **`row_gather` R1 extension** (knob-turn: the output-tile unit list gains matrices; same kernels) — index_select
  along rows over x's leading dims (any rank ≤ 8; one ids row shared by every matrix; x matrix base
  `m · x_tile_rows · tensor_col_tiles`), and embedding ids `(..., B, T)` = `B` output matrices of `T` rows, each
  padded on its own: id `(.., b, t)` is element `(b % 32, t % 32)` of ids tile `(.., b // 32, t // 32)`, its ids span
  at `(b % 32 ≥ 16 ? 2 · 1024 : 0) + (b % 16) · 64`; ids `(4, 1)` are 4 matrices of one row, not 4 rows of one tile.
  A segment becomes (matrix, tile row).
- **`tile_gather`** (index_select along an outer dim: whole tiles move) — output matrix k is x's matrix `index[k]`;
  read each needed source tile once per core and write it to every output position that repeats it.
- **`col_select`** (index_select along cols: single columns move) — output column k is x's column `index[k]`; stage
  the x tiles (or face columns) a block of output tiles needs, deduped within the block, and copy elements with RISC
  loads / stores (a NoC move only carries 16-B-aligned pieces).

Gate (11 cells): `test_op[beam_reorder-…-BFLOAT16-…]`, loose `repeat_kv`, `kv_select_rows`, `mask_beam_reorder`,
`channel_select`, `batched_decode`; `test_repeated_indices[index_select_cols-last_col_48_times]`,
`[index_select_outer-one_matrix_4_times]`; `test_first_and_last_rows[index_select_cols-vocabulary]`;
`test_special_values[bfloat16-index_select_outer]`, `[bfloat16-index_select_cols]`.

**Implementation skill**: /interleaved-parallel

**Verifier notes**: Blocking Model: the `row_gather` extension is a knob-turn on the existing block (`block_matrices`
stays 1, the unit list gains the `out_matrix` axis); `tile_gather` and `col_select` are new reader kinds but still
output-stationary with no dependent axis and no cross-core combine — `/interleaved-parallel` covers their host split
(one rectangle sized to the output tiles, contiguous row-wise ranges in RT args, exactly as `row_gather` does). Build
them performantly, not correct-only (perf conformance as Phase 0: the grid filled, reads batched behind trids, whole-
tile writes, no per-unit barrier) — later perf phases extend these paths, they must not rewrite them. Ordered before
`gather` (Refinement 2) because `col_select` introduces the bit-exact RISC element-copy machinery that every gather
regime reuses. Record every new CB in `l1_ledger.md` (axis accounting, sharing column) and a data-movement budget per
new regime (DRAM crossings per tensor, the cheapest-traffic split considered).

**Done when**: all 11 gate cells pass with every Phase 0 cell still green; `verify_supported` shows 0 in every loud
category; decode / prefill / OPT / RoBERTa device-ns within noise of the Phase 0 numbers above; the regime rows in
`op_design.md` flip from `deferred` to `built` and the ledger is current.

### [x] Refinement 2 — gather on every dim

**Goal**: add `"gather"` to `SUPPORTED["mode"]` (bfloat16, tile_aligned; index_rows one and many; dim_kind cols,
rows and outer — all three are already in SUPPORTED after Refinement 1, so the rectangle needs all three here). Three
compile-time regimes from `op_design.md`:
- **`gather_cols_staged_row`** — each output element picks a column within its own row: stage x's tile row (valid
  face rows only) once per owning core, read the index tile at the output's position whole, pick elements with RISC
  loads / stores, write whole tiles.
- **`gather_rows`** — each output element picks a row within its own column: stage the x tile column once per owning
  core.
- **`gather_outer`** — each output element picks a matrix at its own (row, column): stage the x tiles at that tile
  position across the `x.size(d)` matrices.

The index may be smaller than x along the other dims and of any size along `dim`: address x with x's own geometry,
never the index's. Stage what several output tiles share and never re-read it per output tile (stock `ttnn.gather`'s
per-tile re-read is the 369 ms dead end).

Gate (9 cells): `test_op[attn_topk-…-BFLOAT16-…]`, loose `sort_values`, `smaller_index`, `take_rows`, `last_token`,
`gather_outer`, `gather_rank5`; `test_repeated_indices[gather_cols-wider_than_x]`;
`test_special_values[bfloat16-gather_cols]`.

**Implementation skill**: /interleaved-parallel

**Verifier notes**: all three are knob-turn regimes on the output-stationary split (no dependent axis; `x` is read by
each core that owns part of its tile row / column — "once per owning core" in the regime table). Realize
`gather_cols_staged_row` as two named block operations — `stage_row_block` (fill a resident x-row buffer) and
`pick_block` (index face rows → RISC picks → whole-tile write) — so Refinement 5 swaps only `stage_row_block`'s
realization to the on-chip multicast share for the vocabulary-wide row, without touching `pick_block`. Put the
resident-row predicate (valid face rows of the x tile row ≤ the L1 budget) in `select_variant` from shapes, never the
grid; every TARGET shape fits (594 KiB is the widest, f32 vocabulary), so `gather_cols_streamed_row` stays a deferred
row. `last_token` / `smaller_index` have outputs whose rows end mid-tile: zero the padding rows exactly as
`row_gather` does.

**Done when**: all 9 gate cells pass plus every earlier cell; 0 loud categories; Phase 0 perf cells within noise;
regime rows flipped to `built`; ledger rows + per-regime data-movement budget recorded.

**Outcome**: all 9 gate cells pass bit-exact (golden slices 13/13 and 12/12, 0 XPASS; 28 / 45 golden items now pass) with
one reader / writer pair for the three regimes (`gather_reader.cpp` / `gather_writer.cpp` / `gather_common.hpp`,
regime a CT arg; `stage_row_block` and `pick_block` are separate block operations, so R5 swaps only the stage). Picks run
on both RISCs (A/B: sort_values 35.3 → 24.5 µs, attn_topk 15.6 → 10.2 µs). Measured: sort_values 23.9 µs, attn_topk 9.9,
last_token 3.8; Phase 0 guards decode 2.06 / prefill 14.2 µs (row_gather kernels unchanged). Bound now: the per-core
stage re-read of a shared tile row (sort_values ≈ 9.2× x, DRAM-bound, serialized before the picks) plus ≈ 15 cycles per
picked element per RISC — the shared-row multicast (R5) is the lever; regime rows `built`, ledger and budgets recorded.

### [x] Refinement 3 — Speed up the Qwen3 prefill embedding

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks `qwen3_prefill` (ids `(1, 128)` into the `(151936, 1024)` bfloat16 table,
128 output tiles on 11×10) as a perf target; the prompt's gate is **≤ 12.7 µs (17150 cycles) device time and per call
in a replayed trace**. Phase 0 measures 13.4–14.1 µs device and 14.05 µs per call in a trace (20 calls captured per
trace — one call per trace measures host enqueue, not the op; see `probes/trace_per_call_probe.py`). The request-rate
floor is ≈ 10.9–11.7 µs (≈ 4224 DRAM requests at 0.36–0.40 G/s). The implementer's per-core timeline (changelog) puts
the gap in two places: DRAM read completion follows the physical row on NoC0 (bottom rows done at ≈ 4.5k cycles, top
row at ≈ 16k), and a ≈ 1.4k-cycle per-core tail (the last staging page's moves, a loopback barrier, one 2-KiB write).
Relevant levers in `ttnn/ttnn/operations/examples/master.md`: `noc_placement` (reads of the late-served rows on the
other NoC), `bank_stagger` (rotate each core's issue order), the `double_buffer` / `trid_double_issue` co-tune of the
exposed knobs `STAGING_ROWS` × `STAGING_DEPTH` (capped at `15 − IDS_DEPTH` trids), work-unit balance so the late
rows hold less work (the deferred `half_tile_split` row / a row-group unit), and tail shortening (write the last page's
face rows straight from staging, or split the moves across both RISCs — `split_reader`). These are T1/T2 knobs: try
several in this phase. No SUPPORTED change.

**Done when**: measured device-ns on `qwen3_prefill` improves beyond the noise band (toward ≤ 12.7 µs), per call in a
replayed trace measured the same way and not worse (a second kernel range — e.g. a reader-NoC split by core group —
must not cost more launch time than it saves); golden suite green; no regression across the config-spanning guard set
(one representative per distinct kernel path — `row_gather` one / many, `tile_gather`, `col_select`, each gather
regime — × output placement DRAM / L1), with `qwen3_decode` explicitly in it.

**Outcome**: prefill 14.12 → **9.91 µs device** (median of 7, −30 %) and 14.34 → **10.33 µs per call** in a replayed
trace (gate ≤ 12.7 µs: met), bit-exact, golden slice green, guard set within noise or faster (decode 2.08 / 2.13 µs
device, 2.80 / 2.80 µs per call; OPT 190 → 132 µs; RoBERTa −5 %, kv_select_rows −9 %; other regimes byte-identical).
Three levers, each a knob: split moves (reader moves half of each staging page's rows; −2.9 %), ids as two 64-B
face-row reads (−2.4 %; together −5.8 %), and the NoC read split (`noc_placement`: the rectangle's east half reads on
NoC1, −26 %) — the "request-rate floor" was NoC0's delivery, not DRAM. The NoC split is gated to large read-dominated
shapes with x's banks mixed across the halves (its second kernel range costs ≈ 0.5 µs of dispatch per call: decode,
write-heavy and RoBERTa-like shapes lose with it). Bound now: the ≈ 2k-cycle ids round trip at the start (110 cores on 4
ids pages) and a few last-served cores per NoC (wall 14.1k vs median 11.0k cycles). Next: `ids_broadcast` (R6) and less
work on each NoC's last-served cores (a service-order-aware walk measured flat in its simple form); not pursued — the
gate is met with 2.8 µs to spare.

### [x] Refinement 4 — 4-byte dtypes and non-aligned widths (the remaining TARGET surface)

**Goal**: add `ttnn.float32` and `ttnn.int32` to `SUPPORTED["dtype"]` and `"non_aligned"` to
`SUPPORTED["alignment"]`, across every built regime (`row_gather`, `tile_gather`, `col_select`, the three gather
regimes), natively in the kernels:
- **4-byte elements**: 1024-B faces, 64-B face rows, 4-KiB tiles; float32 NaN payloads and every int32 kept (bits
  never through a float path). The dtype geometry is already CT-derived (`face_row_bytes`, `span_bytes`,
  `slot_bytes` = 1088, landing shift 0); measure the design's lamp for `row_gather` — two 64-B reads per row landing
  straight in the output tile (always 64-B congruent: no staging, no moves) vs one 1088-B span (≈ 0.29 G req/s) —
  and keep the faster.
- **non_aligned**: rows whose width ends mid-tile — copy only the valid columns of the last tile column and write
  zeros into the rest (a partial face row of a byte length that is not a multiple of 16 moves by RISC stores);
  `tile_gather` on partial matrices assembles a copy with zeroed padding rows and columns (x's padding must not reach
  the output); element regimes zero every output column past `shape[-1]`.

Gate (16 cells): `test_op[roberta_positions-…-FLOAT32 / INT32]`, `[beam_reorder-…-FLOAT32 / INT32]`,
`[attn_topk-…-FLOAT32 / INT32]`; loose `topp_sort` (f32), `t5_bias`, `rotary_dim80`, `cols_partial`,
`outer_partial` (int32), `topk_sampling` (f32); `test_first_and_last_rows[float32_partial_last_tile_row]`;
`test_special_values[float32-embedding]`, `[float32-gather_cols]`, `[int32-gather_rows]`.

**Implementation skill**: /numeric-formats-metal, /memory-layouts

**Verifier notes**: both axes extend the structures Refinements 1–2 built (that is why they come after them); bundled
because `outer_partial` (int32 × non_aligned) and `topk_sampling` (float32 × non_aligned) need both, and neither axis
alone is a refinement-sized unit for a data-movement op. From `/numeric-formats-metal` only the dtype-axis and CB-
format derivation apply: there is no compute kernel, so do **not** add a `compute_kernel_config` (the signature is
fixed) and never route bits through DEST. From `/memory-layouts` only the non-aligned (last-tile zero-pad) guidance
applies; the layout stays TILE. This refinement lands the float32 half of Refinement 5's perf contract (`topp_sort`:
gather, cols, one, tile_aligned, float32 — gather / cols come from Refinement 2), so `topp_sort` must pass here,
correct if not yet fast. `t5_bias` (a 1-tile table, 512 output tiles) is where the deferred `resident_table` regime
pays (one table-tile load per core instead of ≈ 150 spans) — build it behind its exact host predicate if it is cheap,
else leave the row deferred. Update the ledger's 4-byte footprint (78.6 KiB for `row_gather` as staged now).

**Done when**: all 16 gate cells pass plus every earlier cell; 0 loud categories; SUPPORTED equals TARGET on every
axis; Phase 0 perf cells (bf16) within noise.

**Outcome**: SUPPORTED == TARGET (float32, int32, non_aligned on all six regimes); all 16 gate cells pass bit-exact
(golden slice 26 / 26 with 10 prior representatives, 0 XPASS; 136 / 136 unit cases). The 4-byte lamp was measured and
kept: row_gather reads 4-byte rows directly into the output tile (f32 −3.6 … −7.4 % vs the 1088-B span on every
profile). `resident_table` was built (T5 bias 178.7 → 18.1 µs). bf16 Phase 0 cells within noise (decode 2.13, prefill
9.98, OPT 131.5, RoBERTa 5.37 µs). Remaining: f32 row_gather request-bound (2 reads per row), `topp_sort` 1.94 ms (R5).

### [x] Refinement 5 — Top-p value gather over the vocabulary: read the row once, share it on chip

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks `topp_sort` (`gather`, x `(1, 151936)` float32, perm `(1, 151936)`; 4748
output tiles of one valid row each) as a perf target; the prompt's gate is **≤ 140 µs (189000 cycles) device time and
per call in a replayed trace** (floor ≈ 69.7 µs measured with a probe kernel; the 19.4 MB of output writes alone
65.6 µs; stock 369.5 ms). After Refinement 4 the cell is correct through `gather_cols_staged_row`, where every owning
core stages the whole 594 KiB valid row from DRAM (≈ 110× the row's bytes). Build the deferred
`gather_cols_shared_row` regime: phase A — each of the P cores reads 1/P of x's valid face rows (one span per tile)
and multicasts its slice to the rectangle into a resident row buffer (`ttnn.Mcast` + `McastArgs`; every core finishes
its own send before blocking on receives); phase B — `pick_block` unchanged. Hide phase A's wait behind the index
face-row prefetch and the output-slot zeroing (both independent of x). Catalog: `shared_input_reuse` (⭐⭐⭐ T3) and
`mcast_topology` in `ttnn/ttnn/operations/examples/master.md`. One T3 lever: this is the whole phase. No SUPPORTED
change.

**Done when**: measured device-ns on `topp_sort` (float32, exactly the flagged config) moves toward ≤ 140 µs and the
per call in a replayed trace is measured; golden suite green; no regression across the guard set (one representative
per kernel path × dtype width × output placement), `sort_values` / `attn_topk` / `topk_sampling` (the other
gather-cols cells, which may stay on the staged-row regime) not slower.

**Outcome**: topp_sort **1940 → 79.3 µs device** (median of 5, 24.5×) and **80.1 µs per call** in a replayed trace (gate
≤ 140 µs: met; SOL probe 69.7 µs), bit-exact. Built `gather_cols_shared_row` as `stage_row_block`'s shared realization
(pick_block and the writer's picks unchanged), but with ONE root multicast instead of the design's P slice multicasts:
each core reads 1/P of the row, the root gathers the slices (unicast + semaphore count) and multicasts the 594-KiB row
once. Measured why: every core multicasting its slice took 572 µs (the multicasts reserve one path and serialize; one at
a time 221, two at a time 263 µs); gather + one multicast 108.7 µs. Second lever, the design's "hide phase A behind the
output-slot zeroing" carried to DRAM: sparse writes (≤ 16 valid rows: padding rows written from one zeroed source during
phase A, valid rows after the picks) 108.7 → 79.3 µs. Index face-row reads measured flat (parked at 0). Guard set (A/B
medians of 5): sort_values / attn_topk (bf16, f32) / gather_rows_128 / gather_outer_256 / decode / prefill / L1 outputs
within ±0.7 %; topk_sampling 260.6 → 246.5 µs, last_token f32 5.74 → 5.51, (1, 8192) f32 L1 80.4 → 19.7 µs. Bound now:
the output's DRAM write stream — with picks and valid-row writes stubbed the op still takes 76.8 µs (18.8 MB of padding
drains at ≈ 250 GB/s alongside phase A's reads), plus a ≈ 3.5-µs tail of 9496 valid-row writes of 64 B. Next (not
pursued — within 1.15× SOL): fewer DRAM requests in phase B (one valid-row span per tile with the face-0 padding zeroed
in every `cb_out` page), and splitting phase A's slice reads over both NoCs (the writer RISC is idle then).

### [x] Refinement 6 — Prefill: broadcast the reuse-shared ids instead of one DRAM read per core

**Type**: perf

**Goal**: settle the ledger's deferred cheapest-traffic split (`ids_broadcast` regime row) on `qwen3_prefill` by
building it. The ids are reuse-shared along `out_tile_col` (every core of a tile row reads the same 32 ids): Phase 0
issues ≈ 110–128 ids reads per prefill call (≈ 3 % of a request-bound budget) and 32 for decode. Swap
`fetch_ids_block`'s realization to a multicast receiver — one fixed sender per tile row's core group reads the ≤ 1088-B
ids span once and multicasts it into `cb_ids` (`ttnn.Mcast` + `McastArgs`; `resolve_rows_block` onward untouched).
The planner's case against it (the ids read is the first dependent step on every core's critical path; mcast + a
semaphore may lengthen that chain) is a hypothesis: validate by building the variant and measuring device-ns, not by
a remove-one-stage ablation. Catalog: `shared_input_reuse`, `mcast_topology`. No SUPPORTED change.

**Done when**: the variant is built and measured on `qwen3_prefill` and `qwen3_decode` (device-ns and per call in a
trace); it is kept only if prefill improves beyond noise with no decode regression, otherwise reverted with the
measured null result recorded; the ledger's cheapest-traffic line and the `ids_broadcast` regime row carry the measured
verdict; golden suite green.

**Outcome**: built and measured — the broadcast is slower, so it is parked off as a live knob (`IDS_BROADCAST = 0`: no
channel attached, the send / receive code compiles out; the default program does what R5's did). Built as one root per
rectangle reading the first-segment ids of the leading ≤ 8 output row tiles (two 64-B face rows each) into `cb_ids`
slot 0 and multicasting them once (`ttnn.Mcast`, fixed sender, Flag, no handshake; channel attached per rectangle and
enabled by the RT arg `ids_keys`, so shapes on one rectangle share one program); bit-exact (16 new cases under `--dev`
with the knob on). Measured (in-session A/B medians of 9, device ns): prefill 9956 → 10745 (+7.9 %; early-launching
root 10521, +5.7 %), decode 2164 → 2227 (+2.9 %; early root 2430); per call in a replayed trace prefill 10.33 →
11.15–11.27 µs, decode 2.80 → 2.81 µs. Why (per-core zones): the per-core ids land at median 1220 / max 1660 cycles
(220 requests on 4 banks queue only ≈ 400 cycles), the broadcast's at ≈ 2070 / 2400 — the root's 8 read issues
(≈ 500 cycles) and the 11 × 10 multicast's delivery tail (450–1000 cycles after the send, ≈ 130 per column) outlast the
queueing they remove, and the saved requests never compete with x's spans (the ids land before any span is issued), so
no co-binding stage would let the saving show: the planner's hypothesis held. Parked default vs the R5 code (bracketed
sessions): prefill 9862 / 9864 vs 9973 / 9859, decode 2147 vs 2149, f32 prefill-shaped, t5_bias, RoBERTa, L1 output all
within noise. Next (not pursued — the measured mechanism says it cannot win at prefill's ≈ 27 cores per ids page): the
same realization on a shape with far more cores per ids page, or column-group multicasts (≈ 10-hop paths) — both still
pay the sender's read-then-send hop on a chain the per-core read finishes in one round trip.

### [x] Refinement 7 — Decode: take the local move off the dependent chain

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks `qwen3_decode` (one id into the Qwen3 table: 32 output tiles of one valid
row each on 8×4) as a perf target. Its gates are met at Phase 0 (2.0–2.1 µs device ≤ 3 µs; 2.80 µs per call in a
trace ≤ 4 µs), but the chain ids → span → local move → write is fully dependent and a `ttnn.clone` of the output's shape
is 1.48 µs device, so ≈ 0.5 µs of headroom remains. Lever: the design's `decode_sparse_write` lamp — for tiles with
≤ 1 valid row, write the output tile's padding regions from a zeroed slot while the ids are in flight, then write the
two face rows straight from the staging slot (16-B congruent DRAM writes), removing the move round trip; optionally the
rectangle orientation (`noc_placement`: 4×8 vs 8×4). Gate on headroom first (`/perf-ceiling-dm`); if the lever is
within the 2–3 % noise band, record the null result. No SUPPORTED change.

**Done when**: device-ns on `qwen3_decode` measured before / after (plus per call in a trace); kept only on a win
beyond noise; golden green; no regression across the guard set (prefill and OPT in particular, which share the
`row_gather` kernels).

**Outcome**: qwen3_decode **2147 → 1847 ns device** (−14.0 %, in-session A/B medians of 15; guard sessions 2141 → 1876 /
1880), bit-exact, golden slice 24 / 24, no SUPPORTED change. Both levers built and kept: `decode_sparse_write` (the
reader writes each valid row's two face rows from its landed span, write state programmed before the span wait; the
writer writes the padding from `MEM_ZEROS` at kernel start; no handshake / move / whole-tile write on the chain;
`cb_output_tiles` not allocated) alone 2147 → 2022 (−5.8 %), and the rectangle (`noc_placement`): the cores launch from
the grid's middle columns outward (590-cycle skew at 8 × 4 from the origin), so the sparse programs take the narrowest
rectangle with its columns centred — 4 × 8: 2022 → 1847 (8 × 4 centred 1910). Also batched_decode 1962 → 1564 (−20 %),
L1 output 2116 → 1680; every other path within noise (prefill, OPT, RoBERTa, kv_select, f32, t5_bias, tile_gather,
col_select, the gather regimes). Per call in a replayed trace flat (2.80 → 2.81 µs): dispatch-bound. Bound now: launch
skew ≈ 270 cycles + one ≈ 2100-cycle chain of which ≈ 800 cycles is cold RISC work (≈ 420 before the ids read, ≈ 395
between the ids landing and the span wait), plus ≈ 150 cycles of the ids read queueing behind the padding at the ids
page's DRAM bank (ablation: ≈ 60 ns). Next (not pursued: outside this refinement's lever): host-precomputed first ids
page / offset and a leaner first-segment path, a bank-aware padding order, and the centred rectangle for the other
latency-bound partial-grid shapes (RoBERTa, kv_select_rows).
