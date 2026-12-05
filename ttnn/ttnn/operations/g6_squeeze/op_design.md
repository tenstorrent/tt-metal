# Operation Design: g6_squeeze

> **Perf 1 (2026-12-05): the copy program below is RETIRED.** The op now takes the spec's
> no-program outcome ("## Programs and storage"): validate(), then the output is the input's own
> device buffer under shape e (`ttnn._ttnn.tensor.experimental_tensor_view`, plan `"view"`): no
> program, no allocation, no value moved. The Blocking Model, kernels, CB and work split described
> below are kept as the history of Phase 0 through Refinement 3; the code was deleted (see changelog.md "## Perf 1").


## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (no arithmetic; no compute kernel) |
| Goal | Return `input_tensor` without its size-1 dim `dim`, values bit-identical, in the input's dtype, layout and DRAM-interleaved placement, as **one** device program that reads every input page once and writes it once, spread over the whole grid with bank-local coalesced transfers. |
| Math | `d = dim + n if dim < 0 else dim`; `out[i_0..i_{d-1}, i_{d+1}..i_{n-1}] = x[i_0..i_{d-1}, 0, i_{d+1}..i_{n-1}]`; equivalently `out_page[p] = x_page[p]` for every page `p` (storage condition) |
| References | `eval/prompts/g6_squeeze.txt` (= `docs/explorations/g6_squeeze/spec/g6_squeeze.txt`), `docs/explorations/g6_squeeze/DOSSIER.md`, `tensix.md`, `risks.md`, `eval/golden_tests/g6_squeeze/feature_spec.py`, `eval/golden_tests/g6_squeeze/helpers.py`, `.claude/references/generic_op_template/`, `tt_metal/hw/inc/api/tensor/tensor_accessor.h:560-572` (bank-local contiguity), catalog `read_coalescing`, `noc_placement`, `double_buffer`, `trid_double_issue`, `bank_stagger` (`ttnn/ttnn/operations/examples/master.md`) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank 3–5, bfloat16, TILE or ROW_MAJOR, DRAM interleaved, on device (or mesh device) | — | buffer address → RT (common), accessor → CT |
| `dim` | `int` (positional-or-keyword) | yes | `[-n, n-1]`, `shape[d] == 1`, storage condition holds | — | host only (shapes the output; never reaches a kernel) |

`dim` canonicalization: `validate()` canonicalizes `d = dim + n if dim < 0 else dim` **before** any other check (after the `isinstance(dim, int)` / `bool` refusal). `dim` is not a registry axis; it rides in the scenario dict.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(d_0, …, d_{n-1})`, `n ∈ {3,4,5}`, `d_d == 1` |
| Dtype | bfloat16 (Phase 0 SUPPORTED) |
| Layout | TILE or ROW_MAJOR |
| Memory | DRAM, INTERLEAVED |

### Output

| Property | Value |
|----------|-------|
| Shape | `e = shape[:d] + shape[d+1:]` (logical); padded shape = input padded shape with entry `d` removed (equal to `e` in every production case) |
| Dtype | `input_tensor.dtype` |
| Layout | `input_tensor.layout` |
| Memory | `input_tensor.memory_config()` (DRAM interleaved), allocated once by the entry point with `ttnn.allocate_tensor_on_device` (positional args) |

### Storage condition (validated, makes the op a page-for-page copy)

| Layout | Condition | Why pages are identical |
|--------|-----------|------------------------|
| TILE | `d < n - 2` | tile plane `(H, W)` unchanged; product of leading dims unchanged → same tile count, same tile order, same page size (2048 B) |
| ROW_MAJOR | `d < n - 1` | row length `W` unchanged, row count `prod(shape[:-1])` unchanged → same page size, same page order |

Consequence: `out.buffer_num_pages() == x.buffer_num_pages() == P`, `out.buffer_aligned_page_size() == x.buffer_aligned_page_size() == A`, and both buffers are DRAM-interleaved over the same `NUM_DRAM_BANKS` banks, so **page `p` of the output sits in the same bank, at the same bank-local index, as page `p` of the input.** The design exploits this (Blocking Model).

## Blocking Model

The op's whole data is one flat sequence of `P` pages. Interleaving maps page `p` to bank `b = p % NB` at bank-local index `j = p / NB`, and **pages with consecutive `j` in one bank are physically contiguous at stride `A`** (`tensor_accessor.h:560-572`: "within a bank every num_banks'th page id is contiguous"; `get_noc_addr(page_id) + k * aligned_page_size`). Because input and output share `P`, `A` and `NB`, a run of `k` bank-local pages is one contiguous `k·A`-byte read from the input and one contiguous `k·A`-byte write to the output **at the same bank-local offset**. The blocking is therefore done in **bank-major page order** `q`: `q` enumerates bank 0's pages (`j = 0..L_0-1`), then bank 1's, …; a contiguous `q`-range is a few contiguous bank-local runs.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| squeezed dim `d` | independent — extent 1, removed from the shape; no data lives "along" it beyond index 0 | none needed (extent is 1 by contract) | 1 (the only legal value; validate refuses others) | contract | not assigned — nothing to split | — |
| DRAM bank `b` (`NB` banks; the page index mod `NB`) | independent — page `p` of the output depends only on page `p` of the input | implicit in the core's `q`-range (a core's range covers ≥1 bank-local run) | whatever the `q`-split gives (typically each core inside one bank, ≤2 banks at a boundary) | `NUM_DRAM_BANKS` (kernel define) + host `split_work_to_cores` result | spread: bank-major `q` order split across the grid, so ~`num_cores/NB` cores share each bank and every bank is loaded evenly | knob-turn (bank-stagger lamp) |
| bank-local page index `j` (`L_b = ceil((P-b)/NB)` pages in bank `b`) | independent — same reason | `block_pages` (pages per transfer block, per CB slot) | `min(pages_per_core_max, floor(STAGE_BUDGET_BYTES / (STAGE_DEPTH · A)))`, ≥ 1 | host constant `STAGE_BUDGET_BYTES` (Phase 0 = 1 048 576) and `STAGE_DEPTH`; `block_pages` derived once on host, passed as CT arg to both kernels | contiguous `q`-ranges from `ttnn.split_work_to_cores(grid, P, row_wise=True)`; per-core `(q_start, q_count)` RT args | knob-turn |
| bytes within a page (`A` bytes) | independent — no dependence inside a page | none: a page is the transfer atom, always moved whole | whole page | `buffer_aligned_page_size()` | not assigned — splitting a page buys nothing (coarser, not finer, is the lever) | — |

Per-axis knob table (Step-1 form, no blanks):

| Axis | Character | Block factor (Phase 0) | Core assignment | Buffer depth | Why |
|---|---|---|---|---|---|
| squeezed dim | independent | 1 (whole extent) | not assigned | n/a | extent 1 |
| bank `b` | independent | runs never cross a bank (contiguity cap) | bank-major `q` split over full grid | n/a | spreads load evenly across all `NB` banks |
| bank-local `j` | independent | `block_pages` = coarsest that fits the stage budget, ≤ per-core share | contiguous `q`-range per core | `STAGE_DEPTH = 2` | one NoC call per block instead of per page (64 B–2 KiB pages) |
| bytes in page | independent | whole page | not assigned | n/a | page = atom |

No intermediate data: the op has a single stage (copy); the stage's output is the output tensor itself. No core collects or coordinates; there is no designated core.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_stage` | `STAGE_DEPTH` (host constant, CT arg to both kernels) | 2 | the reader fills slot k+1 while the writer drains slot k (read on NoC0 / write on NoC1 overlap) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Bank-local contiguity (`tensor_accessor.h:564-572`) | a block's pages must be one bank-local run: same bank `b`, consecutive `j` | each block = `min(block_pages, pages left in the current bank segment, pages left in the core's range)` | a single `noc_async_read` spanning two banks reads unrelated bytes → wrong output |
| Accessor page size must equal the buffer's aligned page size (`tensor_accessor.h:565-569` comment: otherwise runs are not `A` apart) | the stride used to address page `b + NB·j` | host passes `A = buffer_aligned_page_size()` as the accessor page size and CB page size, never `buffer_page_size()` | for RM rows not a multiple of the DRAM alignment the run stride is wrong → corrupted rows (no production row is misaligned: 64/128/256/512/262144 B, but the rule is structural) |
| CB ring wrap | a block must not straddle the CB end | reserve / push / wait / pop are **always whole slots of `block_pages` pages**; a short block (segment tail) uses the front of its slot; both kernels derive the actual page count from the same schedule | a variable-size reservation that wraps makes the contiguous NoC read overrun the CB → L1 corruption |
| L1 budget for the op (BB-05: 1 347 776 B) | `STAGE_DEPTH · block_pages · A` | `block_pages = floor(STAGE_BUDGET_BYTES / (STAGE_DEPTH·A))`, `STAGE_BUDGET_BYTES = 1 048 576 < 1 347 776`; validate refuses (host, `ValueError`) a tensor with `STAGE_DEPTH·A > STAGE_BUDGET_BYTES` (one page cannot be double-buffered) | CB allocation clash with model-resident L1 tensors at launch; largest production page is c17's 262 144 B → 524 288 B, fits |
| NoC transfer size | bytes per `noc_async_read/write` call | none needed: `noc_async_read` / `noc_async_write` split transfers above `NOC_MAX_BURST_SIZE` into bursts internally (`dataflow_api.h:547`, `:876`); `block_pages·A ≤ 524 288 < 2^32` | — |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R-copy-bank**: one program, bank-major coalesced page copy, reader→`cb_stage`→writer, no compute kernel | **built** | every call that passes `validate()` (all 19 golden cases) | `block_pages` bank-local consecutive pages (`≤ 524 288 B`) | minimum for a program: x crosses DRAM once (read), out once (write); no cross-core traffic | fewer NoC read/write calls and fewer `cb_reserve/push/wait/pop` + read/write barriers per byte: c28 goes from 2 101 248 + 2 101 248 per-page transactions to ≈ `P·A/(block_pages·A)` ≈ 1 026 + 1 026 block calls (plus ≤1 extra per bank boundary per core); barrier frequency: **one read barrier per block (reader), one write-flush per block (writer), one final write barrier per core** |
| **R-view**: no program; return the input's device buffer under shape `e` | **deferred** — positive reason: the spec opens this outcome "only where the returned tensor can be formed without [another ttnn op] call"; in this checkout the Python reach of the tensor library's metadata view is a ttnn op (`ttnn/cpp/ttnn-nanobind/pytensor.cpp:1704-1736`: `Tensor.reshape` binds to `ttnn::reshape`), and no other Python route exists (DOSSIER Q1, `tensix.md` Gaps). Reachable the moment the lead answers Q1 (or a binding of `tt::tt_metal::view`, `ttnn/api/ttnn/tensor/tensor_ops.hpp:99`, is allowed): `validate()` already checks the storage condition that is exactly this regime's predicate; the entry point gains one branch before program construction, and R-copy-bank stays as the fallback | storage condition holds (all cases) | none | 0 DRAM crossings (below the program minimum) | n/a |
| **R-copy-page**: one program, global page order, one NoC read + one write per page | **rejected** — superseded by R-copy-bank, which is built *instead of* it (different loop nest: bank runs vs page ids). On RM 64–256 B rows it is transaction-issue-bound (risks.md R5: 4 202 496 transfers for c28); catalog `read_coalescing` measured 3.24× for coalescing the same 128 B rows | — | 1 page | minimum bytes, but `2P` NoC calls | — |
| **R-copy-compute**: reader → compute (`copy_tile` through DEST) → writer | **rejected** — violates the bit-exact rule (a value through a compute engine; NaN payload / denormal hazard, risks.md R2); superseded by R-copy-bank | — | — | — | — |
| **R-staged**: copy into a scratch DRAM tensor or through host, or a second program | **rejected** — forbidden by the spec (one program, no further DRAM tensor, no host); superseded by R-copy-bank | — | — | 2× minimum | — |

Only one regime is built, so no selection predicate or plan report beyond "always R-copy-bank" exists (BB-08: the plan is constant; the entry point may expose `plan = "copy_bank"` as a module constant for reporting).

### Traffic ranking

| Candidate split | DRAM bytes | NoC calls (issue cost) | Cross-core | Verdict |
|---|---|---|---|---|
| (no split) R-view | 0 | 0 | 0 | cheapest; deferred (no legal Python route, see regime row) |
| bank-major contiguous `q`-ranges (R-copy-bank) | read `P·A` + write `P·A` (minimum for a program) | ≈ `2·P/block_pages` + ≤`2·num_cores` boundary splits | 0 | **chosen** |
| global page-order ranges, one call per page | same bytes | `2·P` | 0 | rejected (issue-bound on RM rows) |
| global page-order ranges, coalesced | impossible: consecutive global pages sit in different banks (`read_coalescing` README: "invalid across interleaved pages") | — | — | not realizable |
| "dependent-axis split + combine" | n/a — the op has no dependent axis | — | — | not applicable |

Operand-reuse check: one input, one output; no operand is invariant along the split → no reuse-shared operand, no broadcast row.
Stall-shadow check: the only wait is the writer waiting for the reader's block (and the reader waiting for a free slot); nothing else exists to schedule into it — the double-buffered slot is the overlap.

### Block schedule

Per core (reader and writer are separate kernels walking the **same** schedule derived from `(q_start, q_count, P, NB, block_pages)`):

```cpp
// schedule: walk q in [q_start, q_start + q_count) as bank segments, each cut into blocks
for (segment : bank_segments(q_start, q_count))          // (bank b, j_begin, j_end); usually 1, at most a few
  for (block_idx = 0; block_idx < num_blocks(segment); ++block_idx) {   // n = min(block_pages, left)
      load_block(b, j, n);    // reader: reserve 1 slot, one noc_async_read of n·A bytes from x page (b + NB·j), barrier, push 1 slot
      store_block(b, j, n);   // writer: wait 1 slot, one noc_async_write of n·A bytes to out page (b + NB·j), flush, pop 1 slot
  }
// writer: noc_async_write_barrier() before return (BB-03)
```

| Block operation | Block shape | Resident across it | Intended frequency of inits / barriers |
|---|---|---|---|
| `load_block` | `n ≤ block_pages` bank-local pages of bank `b` (`n·A` bytes, one contiguous run) | nothing beyond the slot being filled | one `noc_async_read` call + one `noc_async_read_barrier` per block; accessor built once per kernel |
| `store_block` | the same `n` pages, same bank, same bank-local offset in the output | nothing | one `noc_async_write` call + one `noc_async_writes_flushed` per block; one `noc_async_write_barrier` per kernel at the end |

Bank-major → page mapping (both kernels): with `base = P / NB`, `rem = P % NB`, bank `b` holds `L_b = base + (b < rem)` pages and its first `q` is `qb_b = b·base + min(b, rem)`; a `q` in bank `b` has `j = q − qb_b` and page id `p = b + NB·j`.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap | On mid-size TILE cases a core's whole share fits in one block (c1: 6144 tiles / ~110–130 cores ≈ 48–56 tiles ≈ 100 KiB), so reader and writer serialize. Expected to be cheap because the full grid is DRAM-bandwidth-bound and reads and writes share that bandwidth (catalog `double_buffer`: "no gain once DRAM-bandwidth-bound"; `trid_double_issue`: large one-block loop within 3 % of best) | cap `block_pages` at `ceil(pages_per_core / 4)` (4 blocks per core) with `STAGE_DEPTH` 2–3 on c1, c5, c22 |
| Grid synchronization | Small cases put 1 page on each of up to `P` cores (c18/c19: 80 tiles → 80 cores × 1 tile; c6: 8448 × 64 B pages → ~65 pages per core, 4 KiB): per-core launch cost dominates (lessons RB-040) | a `MIN_BYTES_PER_CORE` host knob (e.g. 16–64 KiB) → `num_cores = min(grid, ceil(P·A / MIN_BYTES_PER_CORE))`, measured as kernel + start gap on c18, c19, c6, c17 |
| Bank stagger / affinity | bank-major order already gives bank affinity (catalog `read_coalescing`: affinity 0.91–1.28× on top of coalescing); cores of one bank start at the same time | `bank_stagger`: rotate the order in which a core's blocks are issued; or interleave the `q`-split so neighbouring cores sit on different banks (`row_wise` flag A/B, catalog `noc_placement`) |
| Transaction-id pipelining | one barrier per block drains the read queue | catalog `trid_double_issue` (`set_read_trid` / `async_read_barrier_with_trid`), depth 3–4, if the per-core stream is not bandwidth-bound |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM `x` → L1 `cb_stage` | raw bytes (bf16 tiles or RM rows, `A`-byte pages, tile padding included) | reader (NCRISC, NoC0): `TensorAccessor` for `x` with page size `A`; `get_noc_addr(b + NB·j)` → one `noc_async_read` of `n·A` bytes into the slot's `get_write_ptr` | bytes never touch unpack/math/pack: bit-exact by construction |
| L1 `cb_stage` → DRAM `out` | raw bytes | writer (BRISC, NoC1): `TensorAccessor` for `out` with page size `A`; `get_noc_addr(b + NB·j)` → one `noc_async_write` of `n·A` bytes from the slot's `get_read_ptr` | same bank, same bank-local offset as the read |
| Host | shape metadata | entry point allocates `out` (`allocate_tensor_on_device(Shape(e), dtype, layout, device, memory_config)`), builds the descriptor, calls `ttnn.generic_op([x, out], desc)` once | no other ttnn op on `x` or `out`; no host read |

Placement axis (TARGET has no `memory_layout` axis; every case is DRAM interleaved): a sharded input would be a placement change of the same independent split (knob-turn: shard-backed CB), not a new algorithm — not in TARGET, not designed further. Mesh: `generic_op` runs the same program on every device of the mesh; per-device shapes are equal, so the descriptor is device-independent.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one page in bank-major order `q` (blocks of `block_pages` inside a core's range) |
| Grid | `device.compute_with_storage_grid_size()` (runtime value, never a literal) |
| Split | `ttnn.split_work_to_cores(grid, P, row_wise=True)` → `num_cores`, `all_cores`, `core_group_1/2`, `pages_per_core_g1/g2`; cores take consecutive `q`-ranges in the order the split enumerates them |
| Per-core work | RT args `(q_start, q_count)`; `q_count ∈ {g1, g2}` |
| Remainder | handled by `split_work_to_cores` groups; inside a core, segment tails (bank boundary) and the last block are short blocks in a full slot |
| Geometry | `P = x.buffer_num_pages()`, `A = x.buffer_aligned_page_size()` — read from the buffer, so tile padding (`ceil` per image) is inherently right; never computed as `floor(volume/1024)` |
| Kernel groups | one reader + one writer kernel over `all_cores` (≤ 2 rectangular ranges from a row-wise split, BB-17); `num_cores = min(grid_cores, P)` |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_stage` | 0 | `A` (= `buffer_aligned_page_size()`) | `STAGE_DEPTH · block_pages` | spans bank-local `j` (one slot = one block of `block_pages` pages) × `STAGE_DEPTH` slots; streams over banks and over the core's blocks | input dtype (bfloat16 descriptor; bytes are never interpreted) | reader | writer | whole kernel |

CB sync: reader pushes 1 slot (`block_pages` pages) per block; writer waits/pops 1 slot (`block_pages` pages) per block; both iterate the identical schedule → push count = wait count.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `n ≤ block_pages` pages of bank `b`, `j..j+n-1` | raw dataflow | DRAM `x` | `cb_stage`, 1 slot (`block_pages` pages reserved/pushed; first `n` valid) | slot owned by writer |
| 2 | `store_block` | same `n` pages | raw dataflow | `cb_stage`, 1 slot waited | DRAM `out` | slot freed (pop `block_pages`) |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `load_block` | raw_api | `TensorAccessor::get_noc_addr(page_id)` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:554` | `page_id = b + NB·j`; accessor page size `A` | — | — | — |
| `load_block` | raw_api | `noc_async_read(src_noc_addr, dst_l1, size)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:547` | `size = n·A` | DRAM `x` | `cb_stage` | `n` (≤ `block_pages`) |
| `load_block` | raw_api | `noc_async_read_barrier()` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1921` | — | — | — | once per block |
| `store_block` | raw_api | `noc_async_write(src_l1, dst_noc_addr, size)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:876` | `size = n·A` | `cb_stage` | DRAM `out` | `n` |
| `store_block` | raw_api | `noc_async_writes_flushed()` / final `noc_async_write_barrier()` | `dataflow_api.h:1980`, `:1951` | — | — | — | flush per block, barrier once |
| (reference) | raw_api | `TensorAccessor::num_contiguous_pages(page_id, end)` / `contiguous_page_stride()` | `tensor_accessor.h:562`, `:568` | optional assertion that a run of `n` is contiguous | — | — | — |

**Helpers considered and rejected** (all phases are dataflow; there is no compute phase):
| Candidate | Mismatch (file:line) | Reason |
|---|---|---|
| compute helpers (`eltwise_convenience.hpp` `copy`, `tilize`/`untilize`) | any compute path unpacks to SRC/DEST and packs back (`eltwise_chain.hpp` `CopyTile`) | spec rule 3: no value through a compute engine (bit-exact, NaN payloads, denormals) — the op has no compute kernel |
| `local_copy_helpers_dataflow.hpp` `set_read_state`/`read_with_state` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:66-68` (single-packet only, `transfer_size ≤ NOC_MAX_BURST_SIZE`; self-aimed L1→L1 source, :46-57) | the op's reads are DRAM→L1 and multi-packet (up to 512 KiB) |
| `mcast/` (`McastArgs`) | — | no reuse-shared operand; nothing is broadcast |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Coalesced run crossing a bank | bank-major `q`-range of a core can end in one bank and continue in the next | schedule cuts at every bank boundary (Mechanism caps row 1); reader and writer share the same segment walk (put it in one shared kernel header so it cannot drift) |
| Accessor page size ≠ aligned page size | `TensorAccessorArgs` page-size argument defaults/caller choice; contiguity holds only at stride `A` | pass `A = buffer_aligned_page_size()` for both accessors and the CB page size |
| Variable block reservation wrapping the CB | short blocks at segment tails | always reserve/push/wait/pop whole slots of `block_pages` pages |
| Writes in flight at kernel exit (BB-03) | writer only flushes per block | final `noc_async_write_barrier()` in the writer; reader ends after its last read barrier |
| Output metadata (risks R3) | rank 3→2 (c19), dim 1 (c17), negative dim | output shape computed from the canonical `d`; padded shape = input padded shape minus entry `d`; memory config copied from input |
| Program-cache key (BB-07) | RT args carry buffer addresses; CT args carry `A`, `block_pages`, `STAGE_DEPTH`, accessor args | addresses are RT (common) args only; everything that changes the program (shape → `P`, `A`, layout, grid) is in the descriptor's CT args / core ranges |
| Trace (BB-16) | output allocation per call | allocation happens in the entry point before `generic_op`, i.e. at capture; replay allocates nothing |
| `dim` given as `bool` | `isinstance(True, int)` is true in Python | validate refuses `bool` explicitly |
| Huge RM page counts (c28: 2 101 248 pages) | `q` arithmetic in 32-bit | `P < 2^32`; products `NB·j < P` stay in `uint32_t`; byte offsets come from the accessor |

### Structural impossibilities

None beyond `feature_spec.py`'s empty `INVALID`.

## Validation (entry point, `validate()` first line of `g6_squeeze`)

| Check (in order) | Error |
|---|---|
| `dim` is `int` and not `bool` | `ValueError` |
| canonicalize `d = dim + n` if `dim < 0`; `-n ≤ dim < n` | `ValueError` |
| `input_tensor` on device; `memory_config` DRAM + INTERLEAVED | `ValueError` |
| rank `n ∈ {3,4,5}` | `ValueError` |
| `shape[d] == 1` | `ValueError` |
| storage condition (`d < n-2` TILE, `d < n-1` ROW_MAJOR) | `ValueError` |
| SUPPORTED per-axis (`dtype`, `layout` via `tag_layout`), then EXCLUSIONS (none) | `UnsupportedAxisValue` / `ExcludedCell` |
| `STAGE_DEPTH · A ≤ STAGE_BUDGET_BYTES` (BB-05; no golden shape hits it) | `ValueError` |

Registry: `INPUT_TAGGERS = {"layout": tag_layout}` with `tag_layout(inputs, axes) -> inputs[0]["layout"]`; `validate()` builds `({"input_shape": tuple(input_tensor.shape), "dim": dim, "layout": input_tensor.layout},)`.
