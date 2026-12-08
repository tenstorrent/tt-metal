# Operation Requirements: aten_scatter

## Definition
- **Formula**: in place on x, along `d = dim (+ rank if negative)`.
  - `mode="index_copy"`, 1-D index of length n: `x[…, index[k], …] ⊕= src[…, k, …]` for k ∈ [0, n). src has x's shape
    with n at d.
  - `mode="scatter"`, index of x's rank: `x[i_0, …, index[i], …, i_{r−1}] ⊕= src[i]` for every position i of the
    index. Only src's index-shaped corner is read.
  - `⊕` is `=` (reduce None) / sum / prod / mean / amax / amin. `include_self` decides whether x's own value is a
    term.
  - A Python-number src acts as a src tensor filled with torch's conversion of it into x's dtype.
  - Untouched elements keep their bits. Plain writes are bit-exact. An entry outside `[0, x.size(d))` is clamped,
    never written outside x.
- **PyTorch Reference**: `eval/golden_tests/aten_scatter/helpers.py::pytorch_aten_scatter`:
  - index_copy: `index_copy_` / `index_fill_` (number) / `index_add_` (sum) / `index_reduce_`.
  - scatter: `scatter_` / `scatter_reduce_`.
  - Applied on a clone of x, with the index as int64.
- **Import Path**: `from ttnn.operations.aten_scatter import aten_scatter`
- **Function Signature**:
  `aten_scatter(x: ttnn.Tensor, dim: int, index: ttnn.Tensor, src: ttnn.Tensor | bool | int | float, *, mode: str, reduce: str = None, include_self: bool = True, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`.
  It returns x itself. x is bfloat16 | float32 | int32 (bool held in bfloat16), index is int32. All tensors are TILE,
  DRAM interleaved.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Known harness artifact (not an op defect; see verification_report.md)**: the default `eval/eval_test_runner.sh` sets `EVAL_CAPTURE_L1=1`, and `eval/l1_profiling.py` raises `L1ProfilingError: peak_total=0` for any graded test that allocates no L1. That hits `test_empty_index[*]` (an empty index dispatches nothing, by spec) and `test_invalid_call_raises_value_error` (every call raises ValueError before a program exists). Confirm those items with `EVAL_CAPTURE_L1=0 eval/eval_test_runner.sh …` and judge every other item on the default run. Do **not** add a dummy dispatch to the empty-index path to satisfy the instrument.
> **Rectangle rule (prompt)**: SUPPORTED is a rectangle. Each value a refinement adds must work with every value already supported, not only with the golden cases that exercise it. Spot-test the combinations the golden cases skip.
> **Paths that already pass must not slow down (prompt)**: every refinement re-measures qwen3_decode / qwen3_prefill device-ns (Phase 0: 1566 / 2793 ns, Tracy `DEVICE KERNEL DURATION`; `tests/.../aten_scatter/test_aten_scatter_perf.py::test_device_time` under `run_safe_pytest.sh --profile`) and keeps them within noise (2–3 %).

### [x] Phase 0 — Core Implementation (`index_copy_rows`: torch-tt's KV-cache write)

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: mode=[index_copy], src_kind=[tensor], dim_kind=[rows], alignment=[tile_aligned]
- **SUPPORTED op-specific axes**: reduce=[None], include_self=[True]
- **Cores**:
  - Source split of the flattened src tiles over one row-major rectangle; `MIN_SRC_TILES_PER_CORE = 4` (measured)
    sizes it: decode 8 cores, prefill 32.
  - Each core's whole range is one block. The streamed regime takes over above 128 bf16 tiles per core
    (`MAX_BLOCK_BYTES`, `STREAMED_SRC_BLOCK_DEPTH`).
- **Compute config**: none (no compute kernel; bytes never pass the unpacker / packer).
- **Golden baseline**:
  - 8 / 44 items pass with `EVAL_CAPTURE_L1=0`: the 4 Phase 0 cells plus 4 numerics/contract items.
  - The default runner reports 6 / 44. Its 2 failures are the L1-capture artifact above.
  - `verify_supported`: supported_fail 0 (1 under L1 capture, the same artifact), xpass_drift 0, xfail_wrong_mode 0,
    xfail_expected 36.
- **Performance**:

  | Cell | Device | Trace / call | Gate |
  |------|--------|--------------|------|
  | qwen3_decode | 1566 ns | 1.94 µs | ≤ 2.5 µs device, ≤ 3.0 µs trace |
  | qwen3_prefill | 2793 ns | 3.32 µs | ≤ 4.0 µs device |
  | chat_turn | 2122 ns | — | — |
  | scattered_slots | 8339 ns | — | — |

### [x] Refinement 1 — index_copy along the last dim (cols) and an outer dim (whole matrices)

**Goal**: add `"cols"` and `"outer"` to `SUPPORTED["dim_kind"]`. With mode index_copy this is two regimes from
`op_design.md`:
- `outer_tile_move` (knob-turn: the same src-tile split and reader; the writer maps one entry per src tile and always
  writes whole tiles).
- `cols_dest_rmw` (scheme-change: destination ownership).
  - Each touched x tile (tile columns `{p // 32}` × tile rows × matrices) is owned by exactly one core.
  - Every core reads all n entries and applies the ones landing in its tiles.
  - The owner reads the touched x tile (or its face rows) into L1 and places src's columns with RISC-V byte/halfword
    copies, never through the unpacker / packer. It writes back only what it read.

A DRAM write is 16 B at least (8 bf16 elements), so a column write needs this read-modify-write.

**Implementation skill**: /interleaved-parallel

**Verifier notes**:
- **Why R1 is first.** It is anchored to perf target 1 (`topp_mask`, Refinement 3), whose contract needs
  `dim_kind=cols`. It also builds the destination-owned read-modify-write (an L1 copy of owned x pieces, RISC-V
  placement, face-row write-back) that R2's scatter owners and R4's reductions reuse. That is a true dependency: land
  it here.
- **Selection.** One kernel set per variant, selected on the host from the axes. Never a per-tile runtime branch on
  the axes; a branch on index values is fine.
- **Fill the grid.** kt_cache_cols touches 96 x tiles. The skill covers the host plumbing for the touched-tile split
  (`row_wise` placement, per-core RT args).
- **outer.** Reuse Phase 0's reader and the src-tile split unchanged. Only the writer's destination map differs.
- **Don't regress decode/prefill.**

**Done when**:
- Golden `kt_cache_cols`, `batch_slot_outer` and `test_regression.py::test_special_values[bfloat16-index_copy_cols]`
  pass.
- Every Phase 0 item still passes.
- `verify_supported` reports `xpass_drift = xfail_wrong_mode = 0` and no `supported_fail` beyond the L1-capture
  artifact.
- qwen3_decode / qwen3_prefill device-ns are within noise of Phase 0.

**Outcome**: SUPPORTED dim_kind = rows, cols, outer. The 3 target items pass, exact. Golden is 11 / 44 with
`EVAL_CAPTURE_L1=0`, with no XPASS drift.
- Device time: kt_cache_cols 8.7 µs on 64 cores (first version 14.6 µs), batch_slot_outer 3.4 µs on 64 cores (near
  the DRAM floor).
- Phase 0 is within noise: decode 1544 ns, prefill 2857 ns.
- The cols path is RISC-V load-latency bound: Blackhole's RISC L1 data cache is off. Placement is split across both
  data-movement RISCs.
- Open headroom: a multi-step x-piece block (finer units without a per-step round trip) and an index multicast. See
  the changelog.

### [x] Refinement 2 — mode scatter and a number src

**Goal**: add `"scatter"` to `SUPPORTED["mode"]` on every dim_kind (rows, cols, outer). Add `"value"` to
`SUPPORTED["src_kind"]` for both modes. Two regimes:
- `scatter_route` (scheme-change: cross-core routing).
  - **Roles.** Every core in the rectangle is both a sender and an owner. As sender it reads a contiguous 1/N of the
    index's elements and src's matching index-shaped corner. As owner it holds a contiguous range of x's destination
    tiles.
  - **Records.** A sender groups `(u32 element offset in owner range, value bits)` records per owner and pushes each
    bucket with one `noc_async_write` into the owner's symmetric L1 receive area.
  - **Rounds.** Round 1 sends counts, and each owner prefix-sums them into per-sender offsets. Round 2 sends the data.
    A semaphore barrier closes each round (e.g. `McastArgs` `send_signal` / `receive_signal`).
  - **Apply.** Each owner applies its records to an L1 copy of its touched x pieces and writes face rows back (R1's
    write-back).
  - This is the Tensix-to-Tensix contract in `op_design.md` § Dataflow Strategy.
- `value_src` (knob-turn on every variant).
  - The host converts the number to x's dtype the way torch does (bfloat16: to float32 first, then to bfloat16 —
    two roundings) and passes it as a runtime arg.
  - The src reads drop out, and the writer fills one L1 row or tile once (`fill_l1_range`).

**Verifier notes**:
- **Depends on R1.** The owners' read-modify-write is R1's.
- **Build it performantly; R3 tunes, it does not restructure.** `topp_mask` (one tile row of 4748 tiles) must be
  spread over the full grid here. A single owner core is the 10.4 ms stock path. Every core scanning the whole
  permutation is ruled out by the prompt.
- **Sparse cells must not pay for the whole row.** rep_penalty_mask is 128 entries into 4748 tiles; suppress_tokens
  and one_hot come later. Owners touch only the face rows or tiles their records hit. A host predicate on
  `index.numel()` against the destination size may select a "touched-only" regime. That is fine: it is shape-only,
  not data.
- **Geometry.** Address src and x each with their own geometry. The index may be smaller than x along other dims,
  and src larger than the index (`scatter_rows_corner`). Never read index or src padding.
- **2-byte elements.** Never route them as byte-enabled inline writes into L1 (Blackhole ignores `be`; design
  mechanism cap).
- **Duplicates.** Plain writes with duplicates must leave one of the colliding values, never a mix.
- **Cache hit with a new value.** A second call with a different number must hit the program cache (the value is an
  RT arg). Test it.
- **Baseline for R3.** Record topp_mask device-ns and trace per call in the changelog.

**Done when**:
- Golden `topp_mask`, `unsort_cols`, `scatter_rows_corner`, `scatter_outer`, `rep_penalty_mask` and `kv_evict_fill`
  pass.
- `test_special_values[bfloat16-scatter_cols]`, `test_special_values[bfloat16-scatter_value]` and
  `test_empty_index[scatter_value]` pass (the last with `EVAL_CAPTURE_L1=0`).
- Every earlier item still passes. Loud categories are clean.
- topp_mask device-ns and trace per call are measured and recorded.
- Phase 0 device-ns are within noise.

**Outcome**: SUPPORTED mode = index_copy, scatter; src_kind = tensor, value (every dim_kind). The 6 golden cells and the
3 regression items pass, exact. Golden is 20 / 44 with `EVAL_CAPTURE_L1=0`, no XPASS drift.
- **topp_mask baseline for R3: 116.4 µs device, 116.7 µs per traced call** (110 cores). First version: 171.6 µs.
- Other cells: unsort_cols 102.9 µs, rep_penalty_mask 13.7 µs (touched-only owners), kv_evict_fill 5.7 µs.
- Phase 0 is within noise: decode 1563 ns (trace 1.94 µs), prefill 2861 ns.
- The bound is RISC-V scalar work plus the barrier's straggler wait. Per core, in cycles: route 35k and place 30k per
  sender half (both RISCs); barrier wait median 12k (load spread up to 39k); owner pull + apply 32k on BRISC alone.
- Open levers (op_design.md, "R2"):
  - split the owner's pull + apply over both RISCs;
  - 4-byte bf16 records;
  - overlap the block reads with routing;
  - the ~97-cycle pull issue.
  The exact face-row read lamp measured flat.

### [x] Refinement 3 — Speed up the top-p mask scatter (perf target 1)

**Type**: perf

**Goal**: the prompt's perf target `topp_mask` at its full contract: bfloat16 (bool as 1.0 / 0.0) `[1, 151936]`,
scattered along dim 1 by an int32 permutation; TILE, DRAM interleaved, mode scatter, src tensor, dim_kind cols,
tile_aligned, reduce None. R1 and R2 put every part of this contract in SUPPORTED.
- **Gate:** ≤ 100 µs device time **and** ≤ 100 µs per call in a replayed trace (135000 cycles at 1350 MHz).
- **Stretch:** 61 µs (2× the floor).
- **Floor:** 30.61 µs, the minimal kernel on 110 cores with no redistribution. The reads alone take 22.62 µs and the
  writes 8.12 µs.

Start from R2's recorded baseline. Measure the no-peer floor before tuning the routing (`/perf-measure`). Then use
the relevant patterns in `ttnn/ttnn/operations/examples/master.md`:
- `noc_placement`: a row-major rectangle; reads on NoC0, writes on NoC1.
- `double_buffer` / `trid_double_issue`: keep the index and src reads in flight.
- `split_reader`: only if a router RISC is shown to be issue-bound.
- `tensix_all_reduce`: a symmetric receive area, every core works.
- `bank_stagger`: if every core starts its reads on one bank.

No SUPPORTED change.

**Done when**:
- topp_mask is measured at ≤ 100 µs device and ≤ 100 µs per traced call.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per distinct kernel path (index_copy
  rows / cols / outer, scatter rows / cols / outer, value src) × layout × placement.

**Outcome**: topp_mask is **73.1 µs device** (was 116.4) and **73.7 µs per traced call** (was 116.7), against the
≤ 100 µs gate. unsort_cols went from 102.9 to 74.6 µs. Every other cell is within noise, and the golden suite is
20 / 44 with no XPASS, as in R2.
- Levers, all kept:
  - the owner role on both RISCs, with the x pre-read moved off BRISC's sender start (→ 96.6 µs);
  - a trid-grouped sender read pipeline (→ 91.6);
  - a two-pass counting sort with compact 4-B records (→ 81.5);
  - software-pipelined element loops (→ 75.1, zones on);
  - table pulls on their own trid (flat).
- Bottleneck now: the counting sort's RISC-V L1 stores. Count is 23k and place 34k cycles per RISC: two random
  stores at ~10 cycles each plus a ~9-cycle cursor load per element, microbenchmarked. Then the owner's pulls and
  apply, ~20k.
- Next (R8): the three idle TRISCs as extra scalar routers, a scheme change not attempted here. Then cheaper
  per-core pull issue, apply overlapped with the pulls, and balanced owner shares.

### [x] Refinement 4 — reductions: sum, prod, mean, amax, amin, include_self False

**Goal**: add `"sum"`, `"prod"`, `"mean"`, `"amax"`, `"amin"` to `SUPPORTED["reduce"]` and `False` to
`SUPPORTED["include_self"]`. This covers every mode, src_kind and dim_kind supported at this point, in bfloat16.
- **Regime `dest_rmw_reduce`** (scheme-change): destination-owned x pieces plus a combine.
  - Every entry aimed at an element is applied, duplicates included, by the one owner of that element. So no update
    is lost and no two cores race on a tile.
  - For long-row scatters, records reach owners through R2's routing.
- **Rejected:** `src_partition_combine`, which would split the now-dependent src-row axis and combine partials.

**Verifier notes**:
- **Hardest first.** This is the remaining scheme-change, so it lands before non_aligned (R5) and the 4-byte dtypes
  (R7), on the small bf16 surface. R7 then extends it.
- **Precision (prompt MUST rule).**
  - Accumulate in float32, on the RISC-V cores in software or on the vector unit. Never use a bfloat16 or 16-bit
    DEST accumulator, and never pass a float32 operand through the matrix unit's 19-bit source registers.
  - Round a bfloat16 result once, to nearest even.
  - amax / amin are exact (−0.0 equals +0.0). A float NaN wins.
  - include_self False starts from the first entry (or the identity) and leaves untouched elements as they were.
  - mean counts every term (entries, plus one with self). A bfloat16 mean may round the sum before it divides
    (tolerance +2⁻⁸).
  - Any float32 accumulation order meets the bound.
- **Untouched elements.** The untouched elements of a rewritten tile are merged by RISC-V byte copies and never
  unpacked.
- **SFPU route.** If you choose it, see `/numeric-formats-metal` for the UnpackToDestFp32 mechanics. The fixed
  signature has no `compute_kernel_config`.
- **Make the combine dtype-parametric** (CT): float32 accumulation for bf16 / float32, exact wrapping int32. R7 then
  only instantiates it.
- **Report** moe_combine device-ns. The prompt marks it report-only (stock is torch-tt's index_add composition).

**Done when**:
- Golden `moe_combine`, `moe_combine_topk`, `blt_patch_amax`, `kmeans_centroids` and
  `test_special_values[bfloat16-index_add_rows]` pass.
- The float32 / int32 reduction items stay strict-xfail.
- Every earlier item still passes. Loud categories are clean. No `numerical-precision` cells remain.
- moe_combine device-ns are recorded.
- Phase 0 device-ns are within noise.

**Outcome**: SUPPORTED reduce = None, sum, prod, mean, amax, amin; include_self = True, False, on every mode, src kind
and dim kind. The 5 target items pass. Golden is 25 / 44 with `EVAL_CAPTURE_L1=0`; the float32 / int32 reduction
items stay strict-xfail and there is no XPASS.
- Accuracy: moe_combine, moe_combine_topk and blt_patch_amax are bit-identical to torch (float32 accumulation in index
  order, rounded once). kmeans_centroids: PCC 0.999995, RMS 3.2e-3 (torch rounds the bf16 sum before the mean's
  division).
- The combine (`kernels/reduce_math.hpp`) is CT dtype-parametric: R7 only instantiates the float32 / int32 paths.
- **moe_combine: 37.5 µs device** (110 cores). Others: moe_combine_topk 189.7 µs (first version 290.8), kmeans_centroids
  37.6 µs (108.4), blt_patch_amax 85.5 µs (314.4). Phase 0 within noise: decode 1537 ns, prefill 2897 ns. topp_mask
  73.2 µs and unsort_cols 74.6 µs are unchanged.
- Bottleneck: float32 adds in RISC-V software (no F extension), ~72 cycles per element-add, microbenchmarked.
  moe_combine_topk's 524288 adds over 220 RISCs floor at ~130 µs.
- Next levers (scheme changes, not taken):
  - the combine on the vector unit, or the idle TRISCs as extra combiners;
  - a one-hot matmul for rows-mode sums;
  - face-granular scatter sender units across cores (blt's sender side).

### [x] Refinement 5 — partial tiles (non_aligned)

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]` on every supported variant (regime `partial_tiles`, a
knob-turn on each kernel set):
- **Rows of x ending mid-tile** (Phi-2's head dim 80). Write the last tile column's face rows with src's padding
  columns zeroed in the L1 copy first (`fill_l1_range`). x's padding may become zero, never src's fill. A face with no
  valid column may be skipped.
- **Outer moves of partial matrices.** Zero the padding rows and columns the same way before the whole-tile write.
- **scatter / cols index_copy with an index or src whose rows end mid-tile.** Never read the index's padding columns
  as entries. src may be larger than the index.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Ordering.** Partial tiles are a data-access change (difficulty tier "layouts"), so they come before the cheaper
  dtype axis (R7). Gated here are the bfloat16 items. R7 unlocks the float32 / int32 ones.
- **Native, in-kernel only.** Every tensor stays TILE. Apply the skill's non-aligned rule (mask / zero in the reader
  or writer). Its ROW_MAJOR sections do not apply.
- **No wrappers.** Never use `ttnn.fill_implicit_tile_padding` or any other ttnn op; the prompt forbids them.

**Done when**:
- Golden `phi2_kv_decode`, `test_padding_never_leaks[index_copy_rows_head_dim_80]` and
  `test_padding_never_leaks[scatter_cols_partial]` pass.
- `one_hot`, `suppress_tokens`, `outer_partial`, `test_padding_never_leaks[index_copy_outer_partial]` and
  `[scatter_add_rows_partial]` stay strict-xfail on dtype alone (R7).
- Every earlier item still passes. Loud categories are clean.
- Phase 0 device-ns are within noise.

**Outcome**: SUPPORTED alignment = tile_aligned, non_aligned, on every mode, src kind, dim kind and reduce. The 3
target items pass bit-exact, and the 5 float32 / int32 non_aligned items stay strict-xfail on dtype alone. Golden is
28 / 44 with `EVAL_CAPTURE_L1=0`, no XPASS.
- Per kernel set:
  - The src-tile reader zeroes the padding the rows / outer writers move. It uses `kernels/partial_tile.hpp`: NoC
    zeros for whole face rows, `fill_l1_range` for partial ones.
  - The rows writer never writes a last-column right face that has no valid column.
  - A number src gets masked source tiles (rows 2, outer 4 variants).
  - cols bounds its entries by n. index_reduce finishes only a face's valid columns. The scatter sender walks only
    the index's valid columns.
- The axis is a CT flag per kernel set, so aligned kernels compile the pre-R5 code.
- Phase 0 is within noise against the pre-R5 commit on the same board: decode 1569 vs 1544 ns, prefill 2858 vs 2859
  ns (trace 1.94 / 3.35 µs). topp_mask 73.7 µs and the R4 reduce cells are unchanged.
- phi2_kv_decode: 2.08 µs on 24 cores.

### [x] Refinement 6 — Speed up the KV-cache write path (index_copy rows)

**Type**: perf

**Goal**: the Phase 0 variant `index_copy_rows`, the most frequent write of a Qwen3 decode step (56 calls per
token), plus its write-issue-bound many-run cells. No loose case is `attention:`-flagged, so the region follows the
prompt's Performance targets and the measured headroom:

| Cell | Device | Trace / call | Floor or measured alternative |
|------|--------|--------------|-------------------------------|
| qwen3_decode | 1566 ns | 1.94 µs | 1.44 µs / 1.80 µs on 8 cores |
| scattered_slots | 8339 ns on 8 cores | — | 5153 ns on 32 cores, at the same bytes |
| chat_turn | 2122 ns | — | — |

scattered_slots issues about 160 face-row writes per core, so it is bound by the writer RISC's issue rate.

Levers are the design's Perf lamps (`op_design.md`), with the matching catalog entries in
`ttnn/ttnn/operations/examples/master.md`:
- **Writer issue rate:** the reader RISC takes half the band segments' writes after its reads (`split_reader`).
- **Posted writes**, plus `noc_async_posted_writes_flushed`. Completion must still precede program end; the two-step
  decode test checks it.
- **Full-half merge:** one `2·face_bytes` write per half-aligned 16-row run.
- **Partial-band read span:** two face-row reads instead of one 544-B span (decode).
- **Co-tune the grid knob** `MIN_SRC_TILES_PER_CORE` against decode's trace gate.

Also confirm that R1–R5 left the Phase 0 numbers within noise. No SUPPORTED change.

**Done when**:
- Measured device-ns improve beyond noise on scattered_slots, and on qwen3_decode or chat_turn where the lever
  applies.
- qwen3_decode stays ≤ 2.5 µs device and ≤ 3.0 µs per traced call. qwen3_prefill stays ≤ 4.0 µs.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per distinct kernel path × layout ×
  placement.

**Outcome**:
- Measured: scattered_slots 8129 → 4993 ns (−39%), chat_turn 2124 → ~1930 (−9%), qwen3_decode 1573 → ~1500 (trace
  1.94 µs, unchanged), qwen3_prefill 2930 → ~2600 (trace 3.35 → 3.03 µs), kv_evict_fill 5721 → 4983. The other
  kernel paths are within noise.
- Built: the split writes, decided per block on device (`ROWS_SPLIT_MIN_WRITES` = 32), single-packet writes, inline
  clamp, the full-half merge.
- Parked as live knobs, measured slower: posted writes with a per-bank fence, and the tight partial-band read.
  `MIN_SRC_TILES_PER_CORE` re-swept, 4 kept on the traced gates.
- Bottleneck now: decode is latency-bound (index round trip + 8 write issues + ack); scattered is write-issue bound
  on two RISCs.
- Next, and why not now: a data-aware grid lamp would give chat / scattered −13%, but costs decode / prefill +11–22%
  traced, and the run count is device-only data. A read-ahead-preserving reader would let the split pay in the
  streamed regime; no streamed cell is a target.

### [x] Refinement 7 — 4-byte dtypes: float32 and int32

**Goal**: add `ttnn.float32` and `ttnn.int32` to `SUPPORTED["dtype"]` on every variant: plain writes, value src,
reductions, partial tiles. This is regime `four_byte`, a knob-turn:
- `tile_bytes`, `face_bytes` and `face_row_bytes` are already CT geometry from the dtype (4096 / 1024 / 64 B). Every
  offset stays a multiple of 64.
- Plain writes move bits. Float32 NaN payloads are kept. Int32 never passes through float32 or the 19-bit source
  registers.
- Reductions:
  - float32 accumulates in float32.
  - int32 is exact: sum and prod wrap mod 2³², mean is `floor(sum / n)` (`(−7 + 2 + 0) / 3 = −2`), amax / amin exact.
- A number src converts as torch does: float32 round-to-nearest-even; for int32, a float is truncated toward zero.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Why last.** It is the cheapest axis (difficulty tier "precision knobs"), and it extends every structure R1–R5
  built. R4 should already have made the combine dtype-parametric.
- **What applies from the skill.** Its dtype-driven CB-format derivation, and UnpackToDestFp32 if R4 took the SFPU
  route. Its `compute_kernel_config` exposure does not: the prompt fixes the signature. It covers float dtypes only;
  int32 follows the same geometry path.
- **Items it also unlocks.** This refinement also turns on the float32 / int32 non_aligned items held back in R5.

**Done when**:
- Golden `rep_penalty_scores`, `fp32_kv_decode`, `block_table_rows`, `inverse_perm`, `expert_histogram`,
  `tapas_segment_mean`, `first_occurrence`, `group_prod`, `one_hot`, `suppress_tokens` and `outer_partial` pass.
- `test_special_values[float32-index_copy_rows]` and `[int32-scatter_cols]` pass.
- `test_padding_never_leaks[index_copy_outer_partial]` and `[scatter_add_rows_partial]` pass.
- `test_empty_index[scatter_add]` passes (with `EVAL_CAPTURE_L1=0`).
- `xfail_expected` reaches 0 (TARGET fully supported). Loud categories are clean.
- Phase 0 device-ns are within noise.

**Outcome**: SUPPORTED dtype = bfloat16, float32, int32 on every mode, src kind, dim kind, alignment, reduce and
include_self. No kernel or descriptor code changed: the geometry was already CT from x's page size and the R4 combine
dtype-parametric. All 16 R7 golden items pass (golden 44 / 44 expected with `EVAL_CAPTURE_L1=0`, `xfail_expected` 0).
- Accuracy: plain writes bit-exact (float32 NaN payloads, int32 beyond 2^24). The golden float32 reductions are
  bit-identical to torch. int32 is exact.
- Device time: fp32_kv_decode 1.45 µs, rep_penalty_scores 10.7 µs (77 cores), inverse_perm 15.7 µs. In float32,
  qwen3_prefill is 3.96 µs (bf16 2.62) and topp_mask 87.2 µs (bf16 73.9). Phase 0 is within noise: decode 1442–1526 ns,
  prefill 2499–2640 ns.
- Finding: the small-x scatter reductions (expert_histogram 35.7 µs, tapas 62.9, group_prod 67.0) are equally slow in
  bf16. That is R4's touched-only owner bound (`SCATTER_MIN_ELEMS_PER_CORE` gives 1024 entries only 4 cores), not the
  4-byte path. See the changelog.

### [x] Refinement 8 — Speed up the top-p mask scatter toward its stretch

**Type**: perf

**Goal**: take `topp_mask` (Refinement 3's exact contract, now also checked after R4–R7) from R3's recorded result
toward the prompt's stretch of **61 µs** (2× the 30.61 µs floor), device time and per call in a replayed trace.
- Classify first with `/perf-ceiling-dm` and the ablations in `/perf-measure`: is the remaining time the
  redistribution (records, semaphore rounds) or the DRAM reads?
- Then pick the matching `ttnn/ttnn/operations/examples/master.md` patterns:
  - `trid_double_issue` / `double_buffer` for the read stream.
  - `split_reader` if a router RISC is issue-bound.
  - `tensix_all_reduce_ring_transport` / `noc_placement` for the routing traffic.

No SUPPORTED change.

**Done when**:
- topp_mask device-ns and trace per call improve beyond noise on R3's recorded result, moving toward 61 µs.
- The ≤ 100 µs gate still holds. The golden suite is green.
- No regression across the config-spanning guard set (one representative per distinct kernel path × layout ×
  placement).
- If the ceiling analysis shows no reachable headroom beyond R3, the measured null result with its ablation numbers
  is recorded in the changelog instead.

**Outcome**: topp_mask is **62.9 µs device** and **62.9 µs per traced call** (pre-R8 same session 74.2 µs, R3
recorded 73.1 / 73.7), against the ≤ 100 µs gate and the 61 µs stretch. The golden slice is green (44 passed, every
scatter item plus representatives) and no guard cell is slower. Other cells moved too: unsort_cols 74.7 → 45.5 µs,
blt_patch_amax 85.4 → 73.0, group_prod 67.3 → 55.1.
- Classified first: the sender's RISC-V scalar routing (count + place ~50k of ~95k cycles) and the owner's apply were
  the cost, not the DRAM reads or the semaphore rounds.
- Levers kept: the three TRISCs as extra routers of the counting sort (→ 64.6 µs), then as apply helpers of the dense
  owners (→ 62.9 µs).
- Parked or measured null: tight reads, index-first read order, issuer maps, per-core NoC flip, landing groups,
  cursor variants.
- Bottleneck now: the sender start, until ~22.5k cycles, is bound by when DRAM serves each core's reads. The barrier
  waits ~8k for the top rows, whose NoC0 reads land last. The owner's table round trip is ~3.2k.
- Next: fixed-capacity buckets with an in-bucket count, which drop the table round trip (~2.4 µs, which would reach
  the stretch) with an overflow fallback and a well-spread host predicate. Not done: it is a layout change across the
  sender, the owner and the helpers, beyond this refinement's budget.
