# Operation Requirements: aten_sort

## Definition
- **Formula**: for every line `L` of `x` along `d = dim % rank` (the elements sharing every index but `d`):
  `perm = argsort_stable(L)` under torch's total order (`-inf < finite < +inf < NaN`, every NaN equal, `-0.0 == +0.0`,
  int32 exact; ties by ascending position in both directions); `values[..., j, ...] = L[perm[j]]` (x's bits),
  `indices[..., j, ...] = perm[j]`. mode `"topk"` keeps `j < k` of the `largest`-direction order (tie order and the
  choice among elements tied at the k-th place unspecified). Both outputs' tile padding is zero.
- **PyTorch Reference**:
  ```python
  def aten_sort_ref(x, *, mode, dim=-1, k=None, descending=False, largest=True, sorted=True):
      if mode == "sort":
          values, indices = torch.sort(x, dim=dim, descending=descending, stable=True)
      else:
          values, indices = torch.topk(x, k, dim=dim, largest=largest, sorted=True)  # sorted=False: any order
      return values, indices.to(torch.int32)
  ```
- **Import Path**: `from ttnn.operations.aten_sort import aten_sort`
- **Function Signature**:
  `aten_sort(x: ttnn.Tensor, *, mode: str, dim: int = -1, k: int = None, descending: bool = False,
  largest: bool = True, sorted: bool = True, memory_config: ttnn.MemoryConfig = None)
  -> tuple[ttnn.Tensor, ttnn.Tensor]` (values: x's dtype; indices: int32; x's shape, k at `dim` for topk; TILE;
  interleaved, DRAM by default). Fixed by the task: no `compute_kernel_config` parameter.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Golden-suite note**: `test_regression.py::test_invalid_call_raises_value_error` fails under `eval/eval_test_runner.sh` only because the harness's L1 capture demands a positive allocation peak from a test that, by contract, never dispatches (every call raises `ValueError` in `validate()`). It passes under `scripts/run_safe_pytest.sh`. It is not a registry cell (`no_axes_found`); do not try to "fix" it in the op.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED mode**: [sort]
- **SUPPORTED order**: [ascending, descending] — descending built in Phase 0 (`DESCENDING` compile-time flag), promoted by the verifier on golden + stress evidence
- **SUPPORTED shape-derived axes**: dim_kind = [last]; alignment = [tile_aligned, non_aligned] (non_aligned built in Phase 0, promoted by the verifier); row_length = [short]
- **Regimes**: `slab_sort` (lines ≤ 2 tiles, one DEST residency per tile row), `resident_sort` (3–64 tiles, `block_tile_rows` tile rows resident in an aliased in-place ping-pong work area, `num_passes` network passes)
- **Cores**: full grid — tile rows across `split_work_to_cores(grid, tensor_tile_rows, row_wise=True)`; `block_tile_rows = min(core's rows, WORK_L1_BUDGET_BYTES // (2 · line_tiles_padded · 4096))`
- **Compute config**: fixed `fp32_dest_acc_en=True` (keys and positions are raw 32-bit words), SyncHalf; not exposed (fixed signature)
- **Golden baseline**: 15 / 51 passing — 15 `supported_pass`, 35 `xfail_expected`, 1 `no_axes_found` (the harness-affected contract test above); 0 `supported_fail` / `xpass_drift` / `xfail_wrong_mode`

### [x] Refinement 1 — mode topk on short lines

**Goal**: add `"topk"` to `SUPPORTED["mode"]`: `torch.topk(x, k, dim, largest, sorted)` across every cell already supported (float32; `largest` True / False = order descending / ascending; tile_aligned and non_aligned; short lines along the last dim), any `1 ≤ k ≤ n`, `sorted=False` accepted (a sorted result is a valid answer). The output's last dim is `k`: `ceil(k/32)` output tiles per line, and columns `[k, 32·ceil(k/32))` of the last output tile are zero in both outputs. Regimes (op_design.md, Regimes): `topk_tournament` for `k ≤ 64` (after `keys_block` every slab is a sorted 64-run; `log2(line_tiles_padded/2)` tournament levels — a cross-tile compare-exchange between slab pairs keeping the winning 64 as a bitonic run, then one in-slab merge of the winner; emit `ceil(k/32)` tiles), `slab_sort` unchanged for `line_tiles_padded == 2` (emit the first `ceil(k/32)` tiles), `topk_via_sort` for `k > 64` (`resident_sort`, emit only the first `ceil(k/32)` tiles). `k` and `sorted` are compile-time args (program cache).

**Verifier notes**:
- Anchor for Refinement 3: this lands the full contract of the perf-flagged `moe_routing_1024` (float32, topk, descending, last, tile_aligned, short — everything but `mode` is already in SUPPORTED). Build it performantly — the tournament, not a full sort plus a slice, for `k ≤ 64`, and keep Phase 0's tile-row split over the whole grid — because Refinement 3 tunes this path rather than rewriting it.
- Column zeroing past `k` is new. Phase 0 zeroes padding columns only through sentinels (positions `≥ n` restore to (0, 0)); columns `≥ k` hold real elements, so the writer (or `restore`, by column) must zero them explicitly. The output tensor has `ceil(k/32)` tiles per line: writer page index `g · out_line_tiles + t`, not x's `tensor_line_tiles`.
- `nan_patch` stays valid: NaN is the largest key, so for `largest=True` a line's NaNs lead it (edge column 0); for `largest=False` they are selected only after every number.
- The LLK merge / rebuild take `k ∈ {4, 8, 16, 32, 64}` (`topk.h:125`): run the tournament on 64-runs and emit `ceil(k/32)` tiles (op_design.md, Mechanism caps).
- topk's tie order is unspecified (`helpers.check_sort` accepts any valid answer), so the comparator-stable network is not required by the contract here; keys must stay canonical either way (NaN / −0.0 order, values restored bit-exact from positions).

**Done when**: golden `moe_routing_128`, `moe_routing_1024`, `moe_routing_decode`, `knn_16`, `deepseek_routing` (sorted=False), `topk_large_k` (k = 1000) and `mixtral_routing` (non_aligned, top 2 of 8), plus `test_special_values[float32-topk-largest]`, `[float32-topk-smallest]`, `test_ties[float32-topk-largest]` and `test_padding_never_sorted_in[topk_all_33]` pass; the verifier CLI shows 0 `supported_fail` / `xpass_drift` / `xfail_wrong_mode`; every Phase 0 cell still passes with no device-time regression on the sort paths; a second identical call (same `k`, `sorted`) hits the program cache.

**Outcome**: landed — `topk_tournament` (k ≤ 64), `slab_sort` emit-k, `topk_via_sort` (k > 64); every Done-when golden cell passes (golden 26 / 51), Phase 0 cells unchanged in device time. `moe_routing_1024` 31.3 µs on 32 cores (sort of the same shape 39.5 µs), bound by `keys_block`'s stable 64-sorts; Refinement 3 owns the speed-up (changelog.md, Refinement 1 findings).

### [x] Refinement 2 — Long lines, sort: `long_line_sort` (line split across cores + splitter exchange)

**Goal**: add `"long"` to `SUPPORTED["row_length"]` for mode sort (float32, both orders, both alignments, last dim): lines of more than 64 tiles are split over cores and merged, with per-core L1 bounded for any line length (task rule: never an out-of-memory error). Interim `EXCLUSIONS = [{"row_length": "long", "mode": "topk"}]`; long topk is Refinement 4. Design: op_design.md `long_line_sort` row and "Deferred regimes' Tensix-to-Tensix contracts".

**Verifier notes**:
- Scheme-change (the dependent `line_tile` axis split across cores), so it stands alone; no implementation skill covers cross-core combines. Required topology:
  1. Each core reads a contiguous slice of the line's source tiles, **valid rows only**, packed densely into L1 tiles.
  2. Each core sorts its slice with Phase 0's `keys_block` / `network_block`.
  3. Regular sampling: workers unicast samples + a semaphore increment to a coordinator, which sorts them, picks `P−1` splitters and multicasts them. Use the multicast helper (host `ttnn.Mcast` + `attach()`, kernel `McastArgs` `sender(noc).send()` / `receiver(noc).receive()`), not raw `noc_async_write_multicast` + semaphores.
  4. Each core binary-searches the splitters in its run; counts go to the coordinator, prefix offsets come back by multicast.
  5. Each bucket is unicast into its owner's bounded landing area, + a semaphore increment.
  6. Each core re-sorts its bucket and fetches ≤ 31 boundary elements from its left neighbour, so every core owns whole output tiles.
  7. Whole output tiles are written, rows `≥ h_valid` zero.
- Stability: samples, splitters and buckets order `(key, position)` pairs, never keys alone. HF's top-p input holds 151916 tied `−inf`, and the splitters must cut that tie class by position.
- Hardest-first: this comes before long topk because topk with `k > 64` on a long line is "the first k of this sort" (op_design.md `topk_via_sort`). It also comes before the cheaper axes (dims, dtypes): they then extend this structure once instead of being reworked under it.
- This path feeds the perf-flagged `hf_topp` (Refinement 8), so build it performantly from the start:
  - valid-row reads (master.md `read_coalescing`, `bank_stagger`);
  - the full grid;
  - the zero rows `≥ h_valid` of every output tile written in the compute's shadow (they are known before any value; op_design.md stall-shadow table).
- Rectangle: non_aligned long lines are in scope at float32 (sentinels past `n`, as Phase 0). bfloat16 / int32 long cells come with Refinement 7.
- Partial-tick fallback: if the splitter exchange does not land in one pass, a correct bitonic merge-split across cores (`long_line_sort_merge_split`) may ship as `[~]`. It is rejected in the design for traffic, but it is L1-bounded and one dispatch. File the exchange as `Refinement 2b`. Never gather a long line onto one core (it does not fit), and never split the work into several dispatches.

**Done when**: golden `hf_topp`, `test_special_values[float32-sort-long]` ((8, 4096): 8 valid rows per tile row) and `test_ties[float32-sort-long]` ((4, 8192), ties across slices and the exchange) pass, plus added unit coverage for a descending and a non_aligned long sort (no golden float32 cell covers them); long topk cells stay xfail through the interim EXCLUSIONS entry; the verifier CLI is clean; the short-line paths do not regress.

**Outcome**: landed — `long_line_sort` for mode sort (float32, both orders, both alignments, last dim), the full topology
(dense valid-row slices, one-sequence block sort per core, staggered regular samples → coordinator → splitters and count table
via the multicast helper, bucket pulls, neighbour lead exchange, zero rows written first). Golden `hf_topp`,
`test_special_values[float32-sort-long]`, `test_ties[float32-sort-long]` pass; long topk stays xfail through EXCLUSIONS.
`hf_topp`-shaped sort of random logits: 361 µs on 110 cores (median core 293 µs); the serial stage is the coordinator's
4-tile sample sort (~110 µs incl. waits), then phase A (38 µs), valid-row reads (28 µs), bucket pulls (35 µs), splitter
search (27 µs); a few cores per call get a bucket over 2048 slots and sort 4 tiles (+60 µs) — the max. Refinement 8 owns
the speed-up (changelog.md, Refinement 2 findings). Lines past ~225K elements raise ValueError (L1 budget) at the current knobs.

### [x] Refinement 3 — Speed up the perf-flagged MoE routing top-8

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks `moe_routing_1024` as a perf target: `topk(x, 8)` over `(1024, 128)` float32, largest, sorted. That is 32 tile rows of 4 tiles, 128 tiles in. The task's target is ≤ 10 µs (13,500 cycles at 1350 MHz).
- Reference points: stock `ttnn.topk` takes 29.92 µs on 32 cores; moving the 128 tiles in and 32 + 32 out has a 1.5–1.8 µs floor.
- It is compute-bound. One stable 64-element local sort is ~9.2K math cycles (≈ 6.8 µs) per slab (Phase 0 measurement), and a tile row has two slabs.
- Relevant levers (the implementer picks; see `ttnn/ttnn/operations/examples/master.md`, `width_split` for the split and `compute_block_size` for per-call fixed cost):
  - Split each tile row's slabs over cores, a top-8 per slab and then a merge of the k-runs. This is the design's deferred `line_split_short` regime, reusing Refinement 2's landing-CB + semaphore contract.
  - The grid-synchronization lamp: dispatch costs ~3.3 µs at 32 cores and ~5–5.6 µs at 96–110, so size the grid to the work.
  - The network itself: topk needs only the top 8 of each run and no stable tie order.

No SUPPORTED change.

**Done when**: measured device-ns on `moe_routing_1024` improves toward ≤ 10 µs (SOL / measured / gap recorded in changelog.md); the golden suite is green; no regression across the config-spanning guard set — one representative per distinct kernel path (`slab_sort`, `resident_sort`, `topk_tournament`, `topk_via_sort`, `long_line_sort`), both orders.

**Outcome**: landed — new regime `topk_select` (every topk with k ≤ 8 on a short line): one SyncFull DEST residency per
tile row, the line through DEST in chunks of ≤ 4 tiles, an unstable in-register top-8 network on raw x words merging into
a running top 8 kept in DEST. `moe_routing_1024` 31.38 → 6.5 µs (target ≤ 10 µs; SOL 1.5–1.8 µs, gap ≈ 4.8 µs); also
`deepseek_routing`-shaped (64,256) 58.3 → 8.5 µs and (4096,2048) k=8 876 → 146 µs; every other path unchanged (≤ 0.7 %).
Bottleneck now: the SFPU network (3.3K of ≈ 6.6K math cycles per tile row; SFPU-issue bound — ablations in
changelog.md), then read latency and the transposes. Next lever, not taken: `line_split_short` (two cores per tile row
+ one acc exchange, est. −0.5 µs) — the target is met with a 34 % margin and it adds a cross-core protocol.

### [x] Refinement 4 — Long lines, topk: `long_line_topk` (per-core select + candidate gather)

**Goal**: remove `{"row_length": "long", "mode": "topk"}` from EXCLUSIONS: topk over long lines (float32, both orders, both alignments, last dim). For `k ≤ 64`: each core selects its slice's top run (dense valid-row tiles → `keys_block` → Refinement 1's tournament), unicasts it into the collector's landing CB (slot = worker rank) and increments the collector's semaphore; the collector merges `cores_per_line` runs with the same tournament and emits `ceil(k/32)` tiles (op_design.md `long_line_topk`). For `k > 64`: Refinement 2's `long_line_sort`, emitting only the first `ceil(k/32)` tiles.

**Verifier notes**:
- Scheme-change; stands alone. Depends on Refinement 1 (tournament, emit-k, column zeroing) and Refinement 2 (dense valid-row reader, `k > 64`).
- Feeds the perf-flagged `hf_topk` (Refinement 6, ≤ 50 µs against a 14–27 µs valid-row read floor), so build it performantly: every core reads its slice's valid rows, one gather per line, bounded landing area (`cores_per_line × 64 × 32 lanes × 8 B` per line).
- Tile rows holding several lines (Llama's (4, 32000): 4 valid rows) keep one candidate run per line; each dense row is one (source tile, valid row) pair.

**Done when**: golden `hf_topk` passes, plus added unit coverage for long topk with `largest=False`, a non_aligned long line, a multi-line tile row ((4, 32000) float32) and `k > 64` on a long line; EXCLUSIONS is back to `[]`; the verifier CLI is clean; the sort and short-topk paths do not regress.

**Outcome**: landed — `long_line_topk` for k ≤ 64 (dense valid-row slabs, a per-slab column sort on the SFPU, the
slice's first k selected by a RISC k-way merge, the k-run unicast into the collector's landing slot + semaphore, the
collector's writer merging, restoring and writing the line's k) and k > 64 through `long_line_sort` with a k-cut writer;
EXCLUSIONS `[]`. Golden `hf_topk` passes (30 / 51), unit coverage `test_aten_sort_long_topk.py` (35: largest=False,
non_aligned, (4, 32000), k > 64, forced multi-slab / multi-round). `hf_topk`-shaped: 52.4 µs on 110 cores; ablations put
15.5 µs in the collector's 110-way merge, 8.0 in the workers' select, 6.7 in the column sort, 21.9 µs floor with all
stubbed — Refinement 6's starting map (changelog.md, Refinement 4 findings). Sort and short-topk paths unchanged.

### [~] Refinement 5 — Other dims: second_last and outer

**Goal**: add `"second_last"` and `"outer"` to `SUPPORTED["dim_kind"]` across the rectangle (sort and topk, both orders, both alignments, short and long, float32).
- second_last (`down_columns`): lines run down tile columns, which is what the network already sorts. Every block operation is reused without the transposes; the reader and writer walk a tile column (strided whole pages). Positions are row indices. For non_aligned lines the rows `≥ n` of the last tile are sentinels, and the columns past `shape[-1]` are garbage lines the writer zeroes.
- outer (`across_tiles`): each of a tile's 1024 element positions is its own line across `x.shape[d]` whole tiles. The network runs only cross-tile compare-exchange steps, with position = the index along `d` and no transposes. Partial tiles in the last two dims (e.g. `(6, 50, 70)`) put garbage lines in the padding; the writer zeroes those.

**Implementation skill**: /interleaved-parallel

**Verifier notes**:
- New independent-axis splits (tile columns; tile-position sets) across the grid: `/interleaved-parallel` covers the per-core runtime-arg wiring. Which axis to split and how coarse the block is come from op_design.md (`down_columns`: `block_tile_cols × line_tiles_padded`; `across_tiles`: `line_tiles_padded = max(2, next_pow2(n))` whole tiles).
- Each dim kind is its own compile-time variant; the last-dim paths MUST NOT slow down (task rule).
- Long lines down a column or across tiles: native support (Refinements 2/4's line split on the new walk) is the default. If that is more than a focused pass, partial-tick with `EXCLUSIONS = [{"dim_kind": "second_last", "row_length": "long"}, {"dim_kind": "outer", "row_length": "long"}]` (no golden cell sits there) and file `Refinement 5b` for the native path.
- Ordered before dtypes (hardest-first): the new walks are read/write reshaping; Refinement 7 then extends them for its keys once.

**Done when**: golden `head_topk_tokens` (top-64 down 1024 rows) and `outer_topk_2` plus `test_ties[float32-sort-dim0]` pass (the int32 / bfloat16 dim cells `sort_down_50`, `channel_sort` and `test_padding_never_sorted_in[down_columns]` come with Refinement 7); the verifier CLI is clean; no regression on the last-dim guard set.

**Outcome**: partial — `second_last` and `outer` landed in SUPPORTED for short lines in every regime (`down_columns`:
every short regime without transposes, positions from the lane's row; `across_tiles`: cross-tile compare-exchange
network, NaN payloads in the position word), sort and topk, both orders, both alignments; golden `head_topk_tokens`,
`outer_topk_2`, `test_ties[float32-sort-dim0]` pass (33 / 51), last-dim bench shapes within noise. Long lines on the
new dims are on EXCLUSIONS (the verifier's fallback): Refinement 5b.

### [x] Refinement 5b — Long lines down a column and across tiles (line split on the new walks)

**Goal**: remove `{"dim_kind": "second_last", "row_length": "long"}` and `{"dim_kind": "outer", "row_length": "long"}`
from EXCLUSIONS: sort and topk (float32, both orders, both alignments) of lines of more than 64 tiles down a tile
column (`x.shape[-2] > 2048`) or across more than 64 tiles of an outer dim, with per-core L1 bounded for any length
(never an out-of-memory error) and one dispatch.

**Verifier notes** (blocker characterized in Refinement 5):
- Why it is not a knob-turn: Refinement 5's units keep a whole line resident on one core (`WORK_L1_BUDGET_BYTES` caps
  `line_tiles_padded` at 64), and the long machinery (`long_line_sort` / `long_line_topk`) is built per line around
  valid-row packing (one line per group per round). A down-column unit holds 32 lines and an across unit 1024, each
  spanning every tile of the unit.
- across_tiles, the next lever: split the unit's `n` tiles over a group of cores (contiguous tile ranges, all 1024
  lanes), each core runs Refinement 5's across network on its range, then merge across cores tile-for-tile — every
  step of this network is an elementwise tile compare-exchange, so a cross-core step is a whole-tile exchange between
  two cores (bitonic merge-split per lane: `log P (log P + 1) / 2` tile exchanges, all lanes at once; no splitter
  exchange needed). topk with `k ≤ 64` tiles: each core keeps its first `k` tiles per lane, the collector merges the
  group's `k`-tile runs (`long_line_topk`'s landing-slot + semaphore contract, whole tiles per slot).
- down_columns, the next lever: transpose each source tile in DEST (`transpose_dest<32-bit>`) so the tile column's 32
  lines become 32 rows, then reuse `long_line_sort` / `long_line_topk` with "32 lines per tile row" (the multi-line tile
  row already handled by `long_line_topk` for Llama's 4 valid rows), the reader walking the tile column (stride = a
  matrix's tile columns) instead of a tile row; writer: the inverse transpose before the strided page write.
- Ordered right after Refinement 5 (its follow-up); no golden cell sits on these cells, so unit coverage carries the
  Done-when.

**Done when**: unit coverage for a long down-column sort and topk ((4096, 40) at dim 0, both orders, non_aligned) and a
long across sort and topk ((100, 32, 64) at dim 0, k = 5) passes; EXCLUSIONS is back to `[]`; the short paths do not
regress.

**Outcome**: landed — `long_merge_split` for long lines on both walks (sort and topk, both orders, both alignments):
the unit's padded line split into tile ranges over a group of cores (the finest split the grid holds, 2..32 tiles per
core), the short resident network per range with the whole line's directions, its cross-core steps whole-range pulls
between partner cores (semaphore handshake), topk as a tournament of k-tile candidate runs; EXCLUSIONS `[]`. Unit
coverage `test_aten_sort_long_dims.py` (65) incl. the Done-when shapes; short paths within noise. (4096, 40) d0 sort
162 µs / topk k = 5 59 µs on 64 cores; (100, 32, 64) d0 sort 127 µs / topk 108 µs. Bound now: the exchanges (≈ 85 of
162 µs, pulls ≈ 33); next lever, not taken: chunked pulls overlapping the compare-exchange (changelog.md, Refinement 5b
findings). Lines past `32 x 64` tiles (65536 rows / 2048 positions on the p150b) raise ValueError (grid x L1 bound).



### [x] Refinement 5c — Long lines down a column and across tiles (line split on the new walks) (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 5b so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 2 FAIL: acceptance/refinement tests failing:
  - tests/ttnn/unit_tests/operations/aten_sort/test_aten_sort_topk.py::test_topk_matches_torch[128x8-k2-L] - RuntimeError: TT_THROW @ /localdev/jmitrovic/2026_12_04/0747_jmitrovic_conv3d-maxpool-eval/clones/aten_sort_run1/tt-metal/tt_metal/impl/program/program.cpp:430: tt::exception
Bullet 3 FAIL: REGRESSION — prior-passing golden cells no longer pass (responsible cells 32/33). A prior-passing cell that failed, hung, or never ran (suite hung before reaching it) is a regression.
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.

**Outcome**: fixed — `split_tournament`'s `static_assert` (a plain function, compiled into every compute variant) failed on topk_select's 1-tile chunked lines (`LINE_TILES_PADDED == 1`: the unit test above and golden `mixtral_routing`); now gated on `SPLIT_TOPK_TILES != 0`. Unit directory 341 passed; full golden suite 34 passed, 17 xfailed (dtype cells, Refinement 7), zero failures / hangs.

### [x] Refinement 6 — Speed up the perf-flagged HF top-k 20

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks `hf_topk` as a perf target: `topk(scores, 20)` over `(1, 151936)` float32, i.e. 4748 source tiles with one valid row each. The task's target is ≤ 50 µs (67,500 cycles), about twice the read floor.
- Reference points: reading the valid row (594 KiB as 4748 × 1088-B spans) takes 14–27 µs; stock `ttnn.topk` takes 23.45 ms on one core.
- It is read-issue-bound: scattered DRAM reads are bounded by their count.
- Relevant levers on the valid-row reader (see `ttnn/ttnn/operations/examples/master.md`): `read_coalescing` (one wide call per contiguous span), `bank_stagger`, and `double_buffer` / `trid_double_issue` (bytes in flight). Beyond the reader: the per-core select cost, and a single 110 × 20 candidate gather and merge.

No SUPPORTED change.

**Done when**: measured device-ns on `hf_topk` improves toward ≤ 50 µs (SOL / measured / gap in changelog.md); the golden suite is green; no regression across the config-spanning guard set (one representative per kernel path × order × dim kind).

**Outcome**: landed — `hf_topk` 52.1 → 31.4 µs (75 cores; target ≤ 50 µs). Measured levers: k-way selects as loser
trees in each RISC's local memory (worker select 8.1 → 3.8 µs, collector 15.3 → 7.0); split valid-row reads, half of
every row on each NoC (`LONG_TOPK_SPLIT_READS`; load tail 17.3 → 11.1 µs — the 64-B reads are bound by the DRAM
request rate per NoC, 1088-B spans by the DRAM bandwidth, measured slower); arrival tickets (NoC increment-and-get) +
a k-best-heads heap during arrivals + a loser tree over the ≤ k kept runs; `LONG_TOPK_SLICE_TILES` 40 → 64 (fewer runs,
33.0 → 31.4); per-tile pipelined slab loads (−0.3). Other long topk shapes 33–43 % faster; guard set within noise.
Bound now: the serial chain after the slowest core's reads (≈ 11 µs): canonicalize + column sort ≈ 8.2, select 3.9,
then the collector's ≈ 6.5 µs tail (head offers of bunched late arrivals, final tree, DRAM write). Next, not taken (each
≤ ~3 %): the column sort's top-32-only last phase for k ≤ 32, the worker select split over both RISCs, a second collector
RISC (changelog.md, Refinement 6).

### [x] Refinement 7 — dtypes bfloat16 and int32

**Goal**: add `ttnn.bfloat16` and `ttnn.int32` to `SUPPORTED["dtype"]` (bool rides bfloat16; int64 and the narrow integers ride int32) across every built path: slab, resident, tournament, long sort, long topk, down_columns, across_tiles. Only the keys and the CB formats change (op_design.md R4):
- bfloat16: x arrives raw in 32-bit DEST (unpack-to-DEST, never through srcA, which turns NaN into ±inf and −0.0 into +0.0) and widens to its float32 word (`w << 16`) before canonicalize. Values go back out as the 16-bit word. A bfloat16 NaN must stay a NaN; its payload is not required, so no `nan_patch` fetch is needed.
- int32: two's complement maps onto sign-magnitude (negative `w → w ^ 0x7FFFFFFF`), exact, never compared as float32.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- Measured in Phase 0 (implementer): the topk network moves value words in a float mode that flushes subnormal patterns (`0x00000001 → 0`). Small int32 keys and widened bfloat16 subnormals are subnormal patterns. They must use the float32 halving encoding in `aten_sort_common.h` (`key = sign | ((mag >> 1) + 0x00800000)`, the dropped bit as tie bit 30 of the position word); a raw `w ^ 0x7FFFFFFF` key is not enough.
- int32 has no zero or NaN classes. After the transform, −1 becomes sign-magnitude `0x80000000` and must stay a distinct key below 0. The float path's "±0 tie class" would merge them.
- Scope of the skill: the dtype-driven CB-format derivation (`cb_x_tiles` and the values CB follow x's dtype: 2048-B bfloat16 pages; positions / work area / indices stay Int32) and the unpack-to-DEST tagging.
  - Do not expose `compute_kernel_config`: the signature is fixed by the task, and `fp32_dest_acc_en` must stay on.
  - The skill's "zero kernel changes" pass condition does not apply (canonicalize / restore change).
- Ordered last on purpose (hardest-first): it touches every path's canonicalize / restore and CB formats, so it extends the finished structure once. This deviates from the task's R4-before-R5 order; the long-line perf targets are float32, so nothing they need waits on this.
- The writer's x accessor (`nan_patch`) currently uses the values page size; that holds while values and x share a dtype, but derive it from x explicitly.

**Done when**: golden `attn_topk_32`, `mask_sort`, `expert_argsort`, `int_topk_10`, `sort_bf16`, `llama_topk_50`, `expert_argsort_long`, `gpt2_sort_desc`, `sort_down_50` and `channel_sort` pass, plus `test_special_values[bfloat16-sort-descending]`, `test_ties[int32-sort-ascending]`, all four `test_int32_extremes` items and `test_padding_never_sorted_in[down_columns]`. That is every golden cell (`xfail_expected` = 0). The verifier CLI is clean, and the float32 paths do not regress.

### [x] Refinement 8 — Speed up the perf-flagged HF top-p sort

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks `hf_topp` as a perf target: `sort(scores)` ascending over `(1, 151936)` float32 (perf measured on random logits per the task; the golden case holds HF's input). The task's target is ≤ 400 µs (540,000 cycles); 2× the write floor, about 260 µs, is a stretch, not a gate.
- Reference point: stock `ttnn.sort` takes 71.74 ms.
- Write-bound: two 4748-tile outputs are ~131 µs at the measured whole-tile write rate.
- Relevant levers (see `ttnn/ttnn/operations/examples/master.md`):
  - Write rows 1–31 of every output tile (zeros, known before any value) while the sort runs.
  - Batch the writes (`double_buffer`: a block of async writes, one barrier).
  - Balance the buckets on HF's input: 151916 tied `−inf`, split by position.
  - The grid-synchronization lamp.

No SUPPORTED change.

**Done when**: measured device-ns on `hf_topp` improves toward ≤ 400 µs (SOL / measured / gap in changelog.md); the golden suite is green with `hf_topp` on HF's input; no regression across the config-spanning guard set.

**Outcome**: landed — `hf_topp`-shaped sort of random logits **368.9 → 185.3 µs** (median of 3; HF's own input 157.6 µs;
target ≤ 400 µs met, the 260 µs stretch beaten). Levers kept: split valid-row reads over both NoCs + a zero-row gate
(zero rows start after every core loaded: load max 43 → 12.5 µs), exact congruent bucket pulls packed by alignment class
(37 → 11 µs with the writer's half; no more 4-tile bucket sorts), samples filling the sample block (32 → 36), the sample
pool sorted as two halves on two cores with co-rank splitters (93 µs serial sort → 36 µs), the writer's RISC taking half
the splitter searches and the positions' pulls (search 26 → 13 µs), division-free sample ranks, 2-write zero rows.
Parked (measured, no win): reader zero-row help, dynamic zero-page claims, reader index rows. Bound now: three 2-tile
SFPU block sorts (~111 of the median core's 173 µs) and the zero rows' ~140 µs of DRAM writes overlapping a few cores'
pulls (the +12 µs tail); write floor ≈ 143 µs. Next, not taken: cross-lane compare-exchange in the block sort (removes
its 10 slab transposes per 2-tile sort — LLK work), pre-sorted sample runs at the halves' level 0, a placement-aware
zero-row split (changelog.md, Refinement 8).
