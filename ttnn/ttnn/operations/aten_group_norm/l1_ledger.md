# L1 ledger: gen_group_norm

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Decisions consumed from `op_design.md` (Blocking Model). Regime: `resident_row_split`.

Block axes: `sample`, `rows` (H*W tile rows), `cols` (channel tile columns). `Wb = block_width_tiles`, `R = block_rows_tiles` (nominal), `Kt = gather_tiles_per_col`.

Inventory decisions taken before any budget predicate:

| Pattern (Rule 3) | Applied |
|------------------|---------|
| Transform in place | The centred block overwrites the input block (`cb_centred_tiles` aliases `cb_input_tiles`): one block-sized buffer instead of two. |
| Fold into the accumulator | The second moment accumulates each channel column in DEST and packs one tile per column, not one per input tile. |
| Pack into the destination | `normalize_block` packs straight into `cb_output_tiles`; no normalised copy of the block is held. Moments are packed straight into `cb_handoff_out`. |
| Alias disjoint lifetimes | The three compute -> writer payloads (pivot, moments, scale / shift) share `cb_handoff_out`; the two writer -> compute payloads share `cb_bcast_in`; all compute-internal intermediates share `cb_work_a` / `cb_work_b`. |
| No buffer at all | `input_mask` is never read. The pivot is not kept on the root after it is multicast (the solve is pivot-free). Weight and bias are never held on a worker. |

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_input_tiles | `R * Wb` (banked split, Refinement 12: `R * Sn`, the most slots x rows of a core) | `R * Wb` (the block is re-read by centre, both moments and normalize) | `{sample: streams -> 1 block at a time, rows: spans -> R, cols: spans -> Wb}` | input dtype | reader | compute | load -> end of block | Shares its allocation with `cb_centred_tiles` (alias, lockstep). Implemented: for a float32 input this CB id is tagged `UnpackToDestFp32` (its one consumer is the centring `CopyTile`); the alias id `cb_centred_tiles` stays `Default` because FPU helpers read it. |
| cb_centred_tiles | alias of the above | `R * Wb` | `{sample: streams, rows: spans -> R, cols: spans -> Wb}` | input dtype. Under fp32 DEST with a bf16 input this is a 16-bit page on purpose: the stored value is the op's working copy of the input at the input's own precision, and a wide page would double the block (audit 2 under: accepted, the output dtype is bf16) | compute | compute | centre -> normalize | Shares with `cb_input_tiles`. |
| cb_output_tiles | `output_window_tiles = min(R * Wb, OUTPUT_DEPTH_BATCHES * store_batch_tiles)`; banked split (Refinement 12): the whole block, `R * Sn` (`BANKED_OUTPUT_DEPTH_BATCHES = None`) | up to the whole window: writes issued and still in flight (Refinement 3) | `{sample: streams, rows: streams -> window, cols: streams -> window}` | output dtype | compute | writer | normalize / store | Capacity above the live set is the double buffer. Not shared with `cb_gather` (disjoint lifetime): page size differs whenever the stat format is not the output dtype, and the two capacities scale with different symbols. Refinement 3: the capacity is no longer a double buffer but the writer's in-flight window: tiles are issued `store_batch_tiles` at a time as they arrive and popped only behind the one barrier per full window, so every page of the window can be live. Same 16 pages as before on the flagged case (2 x 8 before, 8 x 2 now). |
| cb_pivot_src_tiles | `pivot_rows_tiles * Wb` | same | `{sample: streams, rows: spans -> pivot_rows_tiles (constant, not R), cols: spans -> Wb}` | input dtype | reader | compute | publish_pivot (root) | Not shared with `cb_input_tiles`: it is live while the block is loading. Not aliased with `cb_work_b` (disjoint lifetime): page size differs under bf16 input + fp32 DEST. |
| cb_affine_rows | `2 * Ps` (Refinement 5; `2 * Wb` when the solve is not packed, where `Ps = Wb`) | `2 * Ps` (weight tiles, bias tiles, both needed by the solve; stick `j` is row `j % Rs` of tile `j / Rs`) | `{sample: streams, rows: none (constant), cols: spans -> Wb}` | affine dtype (dataflow payload that never went through DEST) | reader | compute | first block loaded -> end of kernel (root). Implemented: read once per kernel, after the root's first block load, and held across the blocks of a core that owns several samples (popped at kernel end) | Not shared: live across every block of the kernel. |
| cb_scaler | 1 (constant: SUM scaler) | 1 | `{sample: none, rows: none, cols: none}` | Float16_b (reduce scaler convention) | writer on a root, reader on a worker (Refinement 9; one producer per core) | compute | whole kernel | Not shared: live for the whole kernel. |
| cb_group_spread | `S`: 2 (constants: pivot matrix, stats matrix); straddling groups: `P = lcm(C/G, 32) / 32` lane-membership tiles (one group period, 5 at C/G = 10 or 20); interleaved input with C not a multiple of 32 and such groups: `P = ceil(C / 32)`, the whole width as the one period (Refinement 13) | `S` | `{sample: none, rows: none, cols: none}` | stat format | reader | compute | whole kernel (root) | Not shared: live for the whole kernel. |
| cb_handoff_out | `Hn = 2 * max(Wb, Sn)` (`2 * Wb` outside the banked split) | `2 * Wb` (a payload of the root) or `2 * slots` (the moment rows of a block) | `{sample: streams, rows: none (reduced away), cols: spans -> Wb}` | stat format | compute | writer | pivot, moments, scale / shift hand-offs, one at a time | Shared by the three payloads. Not shared with `cb_bcast_in`: opposite direction (the CB would have two producers). |
| cb_bcast_in | `Hn` (`2 * Wb` outside the banked split; there the payload still is `2 * Wb`, the rest is the nominal count the rendezvous pushes and pops by) | `2 * Wb` | `{sample: streams, rows: none, cols: spans -> Wb}` | stat format | writer | compute | pivot through centre; scale / shift through normalize | Shared by the two payloads (the pivot is popped before the second arrives). |
| cb_gather | `2 * Kt * Wb` | same (all arrivals present before the reduce) | `{sample: streams, rows: none (reduced away; scales with the cores of the group via Kt), cols: spans -> Wb}` | stat format | writer | compute | combine (root) | Not shared: remote cores write into it from the end of their own moments onward, which overlaps every other root buffer's lifetime up to the solve. Allocated on every core for address identity. |
| cb_work_a | `Hn` (`2 * Wb` outside the banked split) | `2 * Wb` (solve: both gathered sums); one chunk of second-moment tiles during moments | `{sample: streams, rows: none, cols: spans -> Wb}` | stat format | compute | compute | inside publish_pivot, moments, solve | Shared by every compute-internal intermediate that feeds a sequential helper. Not merged with `cb_work_b`: a helper cannot read and write one FIFO except tile-in-place, and the spread step changes the tile count per group. Implemented: read with linear tile indices, so every stage returns the ring to its base (`advance_ring` in the compute kernel); capacity unchanged. |
| cb_tail_mask | 1 when `H*W % 32 != 0`, else not allocated (constant: 0/1 row mask of the sample's last tile row) | 1 | `{sample: none, rows: none, cols: none}` | input dtype (it multiplies centred tiles of that format) | reader | compute | whole kernel (the core owning a sample's last tile row) | Not shared with `cb_scaler`: both are live for the whole kernel and the page format differs for a float32 input. Not aliased onto `cb_pivot_src_tiles` (unused on a non-root tail core): when the group has one core the root is the tail core and both are live. Allocated last, so no other CB address moves; aligned shapes do not allocate it. |
| cb_work_b | `Hn` (`2 * Wb` outside the banked split) | `2 * Wb` (solve: `e` and `s`); `Wb` during normalize | `{sample: streams, rows: none, cols: spans -> Wb}` | stat format | compute | compute | inside solve; normalize (shift tiles) | Shared between the solve and the broadcast shift tiles (disjoint lifetimes). Same ring-base rule as `cb_work_a`. |
| cb_row_pack | `Rs` when the solve is packed (bfloat16 statistics, `Wb >= SOLVE_PACK_MIN_COLS`), else not allocated (constants: tile `r` has element `(r, 0) = 1`) | `Rs` | `{sample: none, rows: none, cols: none (bounded by the 32 rows of a tile, not by Wb)}` | stat format (left operand of a matmul against stat tiles) | reader | compute | first block loaded -> end of kernel (root). Before it is built its region stages the weight / bias sticks (`2 * Wb` sticks of 64 or 128 B, checked by a `static_assert`) | Not shared with `cb_row_unpack`: `matmul_block` takes its left operand from the front of a CB, and both selector sets are held for the whole kernel. Not shared with `cb_group_spread` for the same reason (that one is a right operand read at an offset). Allocated last with `cb_row_unpack`, so no other CB address moves. |
| cb_row_unpack | `Rs`, same condition (constants: tile `r` has element `(0, r) = 1`, the transpose) | `Rs` | `{sample: none, rows: none, cols: none}` | stat format | reader | compute | first block loaded -> end of kernel (root) | See `cb_row_pack`. The transposes are stored, not derived: `matmul_block` transposes its right operand only. |
| cb_load_credit | `ceil(Sn / stream_cols)` (`Sn = Wb` outside the banked split) pages of 32 B when the load is throttled (Refinement 10: a streamed block with more chunks than `LOAD_AHEAD_CHUNKS`), else not allocated | at most `LOAD_AHEAD_CHUNKS` credits outstanding | `{sample: streams, rows: none, cols: streams -> one credit per chunk of stream_cols columns}` | none (a credit carries no data; the descriptor names the scaler format) | compute (one push per finished centre + moments chunk) | reader (one pop before it issues a chunk beyond its look-ahead; the block's last credits at the end of the block) | load of a block | Not shared: it is the only compute -> reader channel, so any CB it aliased would get a second producer or consumer. Capacity is one page per chunk so the compute kernel never waits to hand a credit over. Allocated last (128 B on the flagged case), so no other CB address moves. |
| cb_spread_out | `1 + NUM_STATS` = 3 stat tiles when a group period is cut into channel chunks (Refinement 13b, plan `spread_peers` > 0), else not allocated | 1 tile (pivot round) or 2 (statistics round) | `{sample: resident, rows: reduced away, cols: contracted -> one group-space row tile per run}` | stat tile (row 0 valid, lane = group) | compute, root (the contraction matmul of `spread_groups` packs into it) | writer, root (row 0 of each tile to every root of the period, then one pop per round) | one exchange round | Not shared: the only compute -> writer channel besides cb_handoff_out, which carries a nominal-count payload of its own at other moments of the same block; aliasing would give the writer two meanings for one front. Capacity is both rounds of a block, so every round starts at the same offset on every root. |
| cb_spread_in | `(1 + NUM_STATS) * Kp` stat tiles, `Kp = ceil(spread_peers / 32)`, when a group period is cut into channel chunks, else not allocated | `Kp` tiles (pivot round) or `2 Kp` (statistics round) | `{sample: resident, rows: reduced away, cols: one ROW per chunk root of the period -> summed over the roots}` | stat tile, row p = partial group sums of the period's chunk p | writer, root (pushes a round once the rows of all `spread_peers` roots have arrived; the rows themselves are written by the peers' writers over the NoC, as for cb_gather) | compute, root (one column-sum reduce per round) | one exchange round | Not shared with cb_gather (same role one level up): the gather of a block is being filled by the group's cores while the pivot round's rows are read, and its layout is per channel column. The two rounds of a block land on different tiles, so a root that is ahead never writes into a round another root still reads. |

## Symbol table

| Symbol | Meaning | Bound | Predicate that establishes it |
|--------|---------|-------|-------------------------------|
| `R` | nominal `block_rows_tiles` | `ceil(sample_rows_tiles / cores_per_sample)` | plan; bounded jointly with `Wb` by the regime predicate |
| `Wb` | `block_width_tiles` = `ceil(C / 32) / col_chunks` (Refinement 8; Refinement 11: `col_chunks > 1` also when the one-chunk plan fits and leaves cores idle) | bounded by the regime predicate (it multiplies every term); the plan lowers it by cutting the channel columns into `col_chunks` equal chunks of whole groups | `l1_bytes_per_core <= L1_BUDGET_BYTES`, evaluated per candidate `col_chunks` by `_select_plan` |
| `col_chunks` | channel chunks of the row split (interleaved input): each chunk is a set of combine groups of its own on `num_cores / col_chunks` cores | a divisor of the group units across the width (`tensor_cols / group_tiles`, or `/ group_period_tiles` for straddling groups), at most `COL_CHUNKS_MAX` and the core count | the one-chunk plan fits: the most chunks that fit the grid and keep every core's tile rows (`COL_CHUNKS_FILL_GRID`; 1 when the row split already takes the grid or the width is one group unit); it does not fit: the fitting count with the most participating cores |
| `Sn` | `slots_nominal`: most slots of a core's block. A slot is a tile column of the block (`Sn = Wb`), or, in the banked split (Refinement 12), a row range of the block's one tile column: one range of the one-chunk row split | banked: `ceil(ranges of an equal-rows run / cores dealt to it)`, 13 on the flagged case | plan (`_banked_work_split`) |
| `Hn` | `handoff_tiles`: nominal page count of `cb_handoff_out`, `cb_bcast_in`, `cb_work_a`, `cb_work_b` | `2 * max(Wb, Sn)` | `handoff_tiles_of()` in the program descriptor (single source for the inventory and the kernels) |
| `gather_rows` | rows of the gather a core writes: one per core of the group, or (banked split) one per slot, i.e. per range of the one-chunk row split | `<= num_cores` | plan |
| `Kt` | `ceil(gather_rows / 32)` (= `ceil(cores_per_sample / 32)` outside the banked split) | `<= ceil(num_cores / 32)` (5 on a 130-core grid) | `cores_per_sample <= num_cores` |
| `pivot_rows_tiles` | `min(PIVOT_ROWS_TILES, sample_rows_tiles)` | 1 in Phase 0 | constant |
| `load_batch_tiles` | reads issued per reader barrier (no L1 term: the block is resident) | `min(R * Wb, LOAD_BATCH_TILES_MAX = 8)` | chosen by the plan |
| `store_batch_tiles` | tiles per writer hand-over | `min(R * Wb, STORE_BATCH_TILES_MAX = 2)` | chosen by the plan |
| `OUTPUT_DEPTH_BATCHES` | output window, in store batches (`output_window_tiles = min(R * Wb, 8 * store_batch_tiles)`, at most 16 pages) | 8 | constant |
| `Rs` | `solve_rows_per_tile`: channel tile columns whose stat rows share one solve tile | `min(Wb, 32)` when the solve is packed, else 1 | plan (`solve_packed`), `solve_packing()` in the program descriptor |
| `Ps` | `solve_tiles` per statistic | `ceil(Wb / Rs)` | same |
| `SOLVE_PACK_MIN_COLS` | least `Wb` for which the solve rows are packed | 2 (measured: `Wb = 2` 16.2 us packed, 17.8 us not) | constant |
| `T_in`, `T_out`, `T_aff` | tile bytes of the input / output / affine dtype | 2048 or 4096 | validation (bf16 / fp32 only) |
| `T_stat` | tile bytes of the stat format | 4096 iff `fp32_dest_acc_en`, else 2048 | resolved compute config |
| `L1_BUDGET_BYTES` | per-core L1 the model leaves to the op | 1048576 | op spec (BB-05) |

## Footprint

```
l1_bytes_per_core =
      R * Wb * T_in                                  # resident block           (rows, cols)
    + output_window_tiles * T_out                    # output window: min(R * Wb, OUTPUT_DEPTH_BATCHES * store_batch_tiles)
    + pivot_rows_tiles * Wb * T_in                   # pivot rows               (cols)
    + 2 * Ps * T_aff                                 # affine rows on the solve tiles (Ps = ceil(Wb / 32) packed, Wb otherwise)
    + 2048                                           # scaler
    + S * T_stat                                     # spread constants (S = 2, or the group period P when groups straddle)
    + (8 + 2 * Kt) * Wb * T_stat                     # hand-off, bcast, work a/b, gather   (cols, cores of the group)
    + [H*W % 32 != 0] * T_in                         # tail mask
    + [solve packed] * 2 * min(Wb, 32) * T_stat      # row selectors: cb_row_pack, cb_row_unpack
    + [load throttled] * ceil(Wb / stream_cols) * 32 # load credits: cb_load_credit (Refinement 10)
    + [period cut] * 3 * (1 + Kp) * T_stat           # spread exchange: cb_spread_out, cb_spread_in (Refinement 13b; Kp = ceil(peers / 32))
```

Single source (verifier, Phase 0): this closed form is `cb_inventory_bytes(cb_inventory(...))` in `gen_group_norm_program_descriptor.py`. The plan's `l1_bytes_per_core` and the program's `CBDescriptor`s are both derived from that one list, so the bound that is checked is the footprint that is allocated.

Only the first term scales with `block_rows_tiles`; every term but the output window and the constants scales with `block_width_tiles`; the gather term scales with the cores of a group. The predicate is evaluated on this closed form; there is no search and no safety fraction. When it fails the call is refused: the finding is then that the row-tile representation of per-channel vectors (`(8 + 2 * Kt) * Wb` tiles holding one valid row each) is the inventory to shrink, before any finer block is considered.

Refinement 8 (inventory before solve, then the knob): the row-tile representation above is unchanged, and a shape whose one-chunk footprint is over the budget is not refused but planned with `col_chunks > 1`, which divides every `Wb` term. No CB was added, resized in its formula, or removed; the data-movement budget is unchanged (every input tile is still read once and every output tile written once; the chunks add no cross-core traffic per core, each chunk has its own pivot / gather / scale-shift rendezvous). Measured plans on the 11 x 10 grid for (1,1,1024,1024): float32, one chunk `1 x 32`: about 1.9 MB (refused before); `col_chunks = 4`, `2 x 8` on 108 cores: 567296 B. bfloat16 + `use_welford` (fp32 statistics): one chunk about 1.5 MB; `col_chunks = 4`: 452608 B.

Refinement 11 (grid-filling chunks, plan policy only): no CB added, resized in its formula, or removed; every `Wb` term shrinks with the chunk width, so a filled plan is never larger per core than the one-chunk plan it replaces ((1,1,1024,1024) bfloat16: `1 x 32` on 32 cores 960512 B -> `col_chunks = 2`, `1 x 16` on 64 cores 501760 B). Data-movement budget unchanged: every input tile is read once and every output tile written once, the pivot rows are read once (each chunk's root reads its own columns of them), and each chunk runs its own pivot / gather / scale-shift rendezvous over `Wb` columns, so the cross-core bytes are the same in total.

Evaluated for the golden shapes (64-core grid, the tighter case for `R`):

| Shape, dtype, DEST | `R x Wb` | `Kt` | `l1_bytes_per_core` |
|--------------------|----------|------|---------------------|
| (1,1,16384,256) bf16, 16-bit | 8 x 8 | 2 | 203 tiles x 2048 = 416 KB |
| (1,1,65536,128) bf16, 16-bit | 32 x 4 | 2 | 207 tiles x 2048 = 424 KB |
| (1,1,1024,256) fp32, fp32 | 1 x 8 | 1 | about 540 KB |
| (4,1,256,64) bf16, 16-bit | 1 x 2 | 1 | about 70 KB |

Measured (verifier, Blackhole 11 x 10 grid, `ttnn.graph.extract_resource_usage_per_core` around the op alone): (1,1,16384,256) bf16 16-bit DEST, `R x Wb = 5 x 8`, `Kt = 4`: 432128 B, equal to the plan; (1,1,65536,128) bf16, `19 x 4`, `Kt = 4`: 333824 B, equal to the plan. The `device_l1_peak_bytes` the golden run records for these cells (485376 / 944128) is larger because the capture window of a golden cell also holds the native `ttnn.group_norm` program of the suite's second check.

Worker-side share of root-only buffers (verifier note): `cb_pivot_src_tiles`, `cb_affine_rows`, `cb_group_spread` and `cb_gather` are allocated on every core for address identity and are used on the root only: `(pivot_rows_tiles + 2 + 2 * Kt) * Wb + 2` pages, 90 of 211 pages for the flagged case. Inside the budget for every Phase 0 shape; to be revisited where the op's L1 competes with resident shards (op_requirements.md, Refinement 2).

Refinement 15c (grid pivot): no CB added, resized or removed (`cb_pivot_rep` is the exact pivot's id on the pages of `cb_handoff_out`, now also bound for a bfloat16 input under an fp32 DEST). Data-movement budget unchanged: nothing more crosses DRAM or the NoC; the root's reader reads 4 elements per group from the pivot rows it already holds and stores the constants inside its own L1.

## Data-movement budget

Boundary: the tier each tensor lives in (DRAM, or other cores' L1 for an L1-interleaved tensor).

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | 1, plus `pivot_rows_tiles * tensor_cols_tiles` tiles read a second time per sample | The block stays resident in `cb_input_tiles` / `cb_centred_tiles` for centre, moments and normalize; the root reads the pivot rows ahead of its block so the pivot can leave before its block has loaded | none. Issue order (Refinement 3): rows outer, columns inner from the core's stagger column, one barrier per `load_batch_tiles`, one push of the block |
| output | 1 | Packed straight into the output window and written once; issued `store_batch_tiles` at a time in the column order of `normalize_block` (from the core's stagger column), one barrier per full window | none |
| weight, bias | 1 per group root (`min(N, num_cores)` small reads of `tensor_cols_tiles` sticks each; a root that owns several samples reads them once) | Reuse-shared along the split axis: only the group root reads them; they reach the workers inside the scale / shift rows | carried by the scale / shift multicast |
| input_mask, negative_mask | 0 | Derived data, never read | none |
| pivot (derived) | 0 | Computed on the root | 1 multicast of `Wb` row tiles (`Wb * T_stat` bytes) per group |
| moments (derived) | 0 | Computed on every core | `4 * Wb` unicasts of 16 elements per core to the group root (`2 * Wb * 32` elements per core) |
| scale, shift (derived) | 0 | Computed on the root | 1 multicast of `2 * Wb` row tiles per group |

Totals for the flagged case (1,1,16384,256) bf16, 64 cores: DRAM 8.39 MB in (+16 KB pivot rows, +1 KB affine) and 8.39 MB out; cross-core 16 KB + 32 KB multicast payload and 64 x 1 KB of unicast rows.

> Cheapest-traffic split considered: positions across the grid with the block resident and a shared pivot (`resident_row_split`): input 1 crossing, output 1 crossing, three small cross-core transfers per group. Implemented: the same split. It is the cheapest considered; the alternatives either re-read the input from DRAM (`channel_group_split`, `dram_three_pass`: +1 to +2 input crossings, 8.4-16.8 MB here) or add a rendezvous for the same bytes (`two_round_exact_mean`).

## Regime `streamed_two_pass` (Refinement 15b), as built

An interleaved input whose slice per core fits no resident plan. Every core owns one tile column of one sample
(`Wb` = 1, as in the banked split) and its rows are cut into sub-blocks (the slots of the block) of `Rs2` tile
rows, the last one what is left. What is resident is no longer the block but a ring of `K` sub-blocks; every other
buffer is the banked split's at `Wb` = 1, with two differences (rows marked **changed**).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_input_tiles + cb_centred_tiles (**changed**) | `K * Rs2`, one allocation, two ids; pushed and popped `Rs2` pages at a time whatever the sub-block's rows (a short last sub-block leaves the rest of its quantum unused) | `Rs2` under work + up to `(K - 1) * Rs2` loading | `{sample: 1, rows: batches -> Rs2 (the block's rows stream through twice), cols: 1}` | input dtype | reader (both passes) | compute | pass 1: load -> centre -> moments -> popped; pass 2: load -> centre -> normalize -> popped | Alias, transform in place, as in the resident plans (the centred sub-block overwrites the loaded one). Why `K` = 2 and not 1: with one sub-block the DRAM idles for the whole of each sub-block's compute and the engine for the whole of each load. Why not the block: it does not fit (the regime predicate). |
| cb_output_tiles | `min(K * Rs2, TWO_PASS_OUTPUT_DEPTH_BATCHES * store_batch_tiles)` = 16 | 16 | `{rows: streams}` | output dtype | compute (pass 2) | writer | pass 2 | Not shared with the ring: pass 2 reads the ring while it packs the output. A window of a sub-block was not taken: every page of it is a row less per sub-block. |
| cb_handoff_out, cb_work_a, cb_work_b (**changed**) | `Hn = 2 * max(Wb, 1)` = 2: one SUB-BLOCK's moment rows (the banked split: the block's, `2 * Sn`) | 2 | `{rows: none (reduced), slots: batches -> 1 per hand-over, stats: spans -> 2}` | stat format | compute | writer / compute | one hand-over per sub-block, popped whole by the writer once its rows are on the wire | Sized by the hand-over, not by the block: a core has up to hundreds of sub-blocks, and `2 * Sn` rows per ring would cost what the ring saves (`Sn` = 14 on the 537 MB input: 4 rings of 28 tiles against 4 of 2). |
| cb_bcast_in (**changed**) | `2 * Hn` = 4: two payloads | pivot payload (kept for pass 2) + scale / shift payload | `{cols: spans -> Wb, payloads: spans -> 2}` | stat format | writer (two rendezvous) | compute | pivot: both passes; scale / shift: pass 2; both popped at the end of the block | Why not a copy of the pivot in a CB of its own: the same pages plus a copy pass; why not popping the pivot and sending it again: a third rendezvous. The second payload lands at `Hn` pages behind the base on every core (address identity holds: every core has pushed one payload before). With the exact pivot `cb_pivot_full` stays an id on these pages; the pivot tiles are the first `Wb` of them in both passes. |
| cb_gather | `2 * Kt * Wb`, `Kt = ceil(gather_rows / 32)`, `gather_rows` = the sub-blocks of a combine group | all | `{sub-blocks of the group: spans -> gather_rows, cols: 1}` | stat format | writers of the group (one row per sub-block) | compute (root) | combine | The banked split's (a row per slot). What bounds it: `gather_rows = cores_per_sample * Sn`; 140 rows = 5 tiles per statistic on the 537 MB input. |
| cb_pivot_src_tiles, cb_affine_rows, cb_scaler, cb_group_spread | as the banked split at `Wb` = 1 | | | | | | | unchanged |
| cb_load_credit | not allocated | | | | | | | The ring is the throttle: the reader has a sub-block's pages only once the compute kernel popped one. |

`Rs2` (`sub_block_rows_tiles`) is not a constant: `_two_pass_plan` takes the most rows whose plan fits
`l1_budget_bytes` (walking down from `budget / (K * T_in)`), then evens them out over the rows of a core
(`ceil(core_rows / sub_blocks)`), so the last sub-block is not a stub. `K` = `TWO_PASS_RING_CHUNKS`.

| Shape, dtype, DEST | cores | `Rs2` | sub-blocks per core | `gather_rows` | `l1_bytes_per_core` | resident plan |
|--------------------|-------|-------|---------------------|---------------|---------------------|---------------|
| (1,1,262144,256) bf16, 16-bit (134 MB) | 80 (8 bank columns x 10) | 205 | 4 | 40 | 913,408 | refused (the block alone is 596 tiles = 1.2 MB per core on 110 cores) |
| (1,1,1048576,256) bf16, 16-bit (537 MB) | 80 | 235 | 14 | 140 | 1,048,576 | refused |
| (1,1,1048576,64) bf16, 16-bit (134 MB) | 110 (2 columns x 55, row-major runs) | 199 | 3 | 165 | 905,216 | refused |
| (2,1,131072,256) fp32, fp32 (268 MB) | 80 (8 bank columns x 2 samples x 5) | 103 | 8 | 40 | 989,184 | refused: 2.4 MB |
| (1,1,65536,256) bf16, fp32, 850 KiB per core held by another tensor (589,888 B free, budget 573,440 B) | 108 | not this regime: a resident plan fits what is free (`resident_row_split`, 4 channel chunks, 76 x 2 tiles per core) | | | 448,512 | 928,000 B on a free device (one chunk, 19 x 8 tiles on 110 cores), which is what the call takes again once the tensor is gone |

### Data-movement budget, `streamed_two_pass`

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | **2**, plus the pivot rows a third time on each root (`pivot_rows_tiles` tiles per sample and tile column) | The slice of a core does not fit L1 next to anything, so the moments and the result cannot be taken off one load. Pass 1 and pass 2 each read every tile once, `load_batch_tiles` = 2 reads in flight per core (one DRAM bank per core) | none |
| output | 1 | packed into the output window in pass 2 and written once | none |
| weight, bias | 1 per combine group (one stick each: the root's tile column) | unchanged | carried by the scale / shift multicast |
| pivot (derived) | 0 | | 1 multicast of 1 row tile (+ the regime word with the exact pivot) per group |
| moments (derived) | 0 | | 4 unicasts of 16 elements per SUB-BLOCK to the group root (the resident plans: per slot / per core) |
| scale, shift (derived) | 0 | | 1 multicast of 2 row tiles per group |

> Cheapest-traffic split considered: the resident plans (input 1 crossing). They are refused here: the predicate
> is that none fits. Implemented: input 2 crossings, the least a non-resident block allows (the statistics need
> every element before any element can be normalised). Not taken: `dram_three_pass` (3 crossings).

Measured (Blackhole 11 x 10, device kernel duration, 3 launches each, this op / the native op with
`use_welford=True` on an 8 x 8 grid): (1,1,262144,256) bf16 0.88 / 2.53 ms; (1,1,1048576,256) bf16 3.44 / 9.80 ms;
(1,1,1048576,64) bf16 1.02 / 2.80 ms; (2,1,131072,256) float32 1.82 / 4.26 ms. Three crossings of 134 MB at the
377 B/cycle the banked store reached is 1.07 M cycles.

The L1 that is free (`_pressured_budget`): no buffer; a second plan of the same inventory, chosen against
`floor((free - L1_FREE_MARGIN_BYTES) / L1_BUDGET_QUANTUM) * L1_BUDGET_QUANTUM` where the CBs of the plan chosen
against `L1_BUDGET_BYTES` would reach an allocated L1 buffer (`free` = the lowest allocated L1 address, from
`ttnn.get_memory_view`).

## Refinement 15 (exact pivot of a float32 input), as built

No allocation is added and none is resized: the plan's `l1_bytes_per_core` is what it was for every call. Three
CB ids are added on pages that exist (plan `exact_pivot`: a float32 input with float32 statistics, not the spread
exchange); each is tagged `UnpackToDestFp32`, which is why it is an id of its own next to the id the FPU reads
the same pages by.

| CB | Capacity (pages) | Transfer | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_pivot_rep | `Hn`, **no allocation**: id on the pages of `cb_handoff_out` | `Hn` (nominal, pushed and popped whole) | `{sample: 1 block, rows: none (one value per group on every row of a tile), cols: spans -> Wb}`; + 1 word on page `Wb` (the block's regime) | stat format (float32) | reader (root) | compute (root) | block start -> the root's pivot hand-over; popped at the end of the block (that pop is the reader's gate for the next block) | Alias, disjoint lifetimes + transform in place: `cb_handoff_out` is idle from the end of a block to the next pivot hand-over, which packs the pivot over the values tile by tile (tile i is unpacked before it is packed). Why not `cb_work_a` / `cb_work_b`: compute-internal rings, the reader has no gate on them. Why not a CB of its own: `Wb` more float32 pages on every core (address identity), which the compact plans do not have (964,608 of 1,048,576 B). |
| cb_pivot_rep (grid pivot, Refinement 15c: bfloat16 input, fp32 DEST) | `Hn`, **no allocation**: the same id on the same pages of `cb_handoff_out` | `Hn` (nominal, pushed and popped whole) | `{sample: 1 block, rows: row 0 only, cols: spans -> Wb}`: the rounding constant of each group on its lanes, or one word per channel column where groups are whole tile columns | stat format | reader (root) | compute (root) | behind the block's first issued reads -> the root's pivot hand-over; popped at the end of the block | Shares the exact pivot's row above (same id, same alias, same lifetime; the two plans exclude each other: float32 against bfloat16 input). The pivot rows are packed over the constants tile by tile (a column's constant is read before the pivot reaches its page). Why not a CB of its own: as above. No byte is added to any plan. |
| cb_pivot_full | `Hn`, **no allocation**: id on the pages of `cb_bcast_in`; never pushed or popped | `Wb` | `{rows: none (the pivot on every row), cols: spans -> Wb}` | stat format (float32) | writer (the rendezvous into `cb_bcast_in`) | compute (centre_block, CopyTile into DEST) | pivot rendezvous -> end of centre + moments | Alias of `cb_bcast_in`: the same bytes, read without the FPU's operand register. `cb_bcast_in` stays the synchronisation id (wait / pop). |
| cb_pivot_src_exact | **no allocation**: id on the pages of `cb_pivot_src_tiles` (TILE input: its own pivot rows, or the input shard); never pushed or popped | `pivot_rows_tiles * Wb` | `{rows: spans -> pivot_rows_tiles, cols: spans -> Wb}` | input dtype (float32) | reader (through `cb_pivot_src_tiles`) | compute (root: x - r in DEST) | publish_pivot | Alias of `cb_pivot_src_tiles` (the plain pivot of the same program reads those pages through the FPU). A tilized ROW_MAJOR input has `cb_input_tiles` for this (already unpacked straight to DEST). |

Data-movement budget: unchanged per tensor (input 1 DRAM crossing in, output 1 out; a resident shard none). The
pivot multicast is `PIVOT_FLAG_BYTES` = 64 B longer in the dynamic regime (the regime word); in a tight block the
root's reader issues `9 * Wb` copies inside its L1 (row 0 onto the rows of the per-group value tiles; compact
statistics: the same on every core's writer for the unpacked pivot rows).

## Refinement 14 (native unit tests: shards of several samples, cut periods, L1 fallbacks of a shard), as built

Regime `shard_resident` only; a plan that fitted before is the same plan with the same buffers. `B = shard_blocks` (whole samples a shard holds, 1 unless the shard is taller than a sample), `Rw = stage_rows_tiles` (tile rows of the padded-stick staging block per hand-over, `R` unless the plan does not fit).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| shard-backed ids (`cb_input_tiles` / `cb_pivot_src_tiles` on a TILE input shard, `cb_input_sticks` / `cb_input_shard`, `cb_output_tiles` / `cb_centred_tiles` on a TILE output shard, `cb_output_sticks` / `cb_output_shard`) | `B * R * Wb` = the shard, **no allocation** | `R * Wb` (one block at a time) | `{sample: spans -> B (resident, the caller's shard), rows: spans -> R, cols: spans -> Wb}` | as before | as before | as before | one block, then the id stands at the next block of the shard | Every id on a shard is pushed and popped a whole block per block, so it walks the shard and never wraps inside it. The root's `cb_pivot_src_tiles` is handed (TILE input) or advanced by (ROW_MAJOR input) the whole block for that reason. |
| tile block of the op's own (ROW_MAJOR out; ids `cb_centred_tiles`, `cb_normalized_tiles`, + `cb_input_tiles`, `cb_pivot_src_tiles` for a ROW_MAJOR input) | `R * Wb` whatever `B` | `R * Wb` | `{sample: streams -> 1 block at a time, rows: spans -> R, cols: spans -> Wb}` | output dtype | compute | compute | centre -> untilize, per block | A ring of one block reused by every block of the shard: compute is its only producer and consumer and the blocks are sequential. |
| cb_centred_tiles (`B > 1`, H*W % 32 != 0, TILE out) | `R * Wb`, **own allocation** (otherwise an id on the output shard) | `R * Wb` | as above | output dtype | compute | compute | centre -> normalize | Why not the output shard as for `B = 1`: the tail mask is packed in place at offsets from the write pointer, which is back at the block's first tile only on a ring of one block; on a shard of `B` blocks it stands at the next block. One block added on this combination only; normalize then packs into `cb_output_tiles` on the shard (pack into the destination). |
| cb_input_sticks / cb_output_sticks (padded sticks) | `Rw * Wb`, one shared allocation; `B > 1`: one allocation each | `Rw * Wb` | `{sample: streams, rows: streams -> Rw (was spans -> R), cols: spans -> Wb}` | input / output dtype rows of whole tiles | reader (L1 -> L1 stick copies, one window per hand-over) / compute (untilize) | compute (tilize, a tile row at a time) / writer (one window per hand-over) | load -> tilize / untilize -> store | `B = 1`: input and output staging alias (the tilize has taken every window before the untilize packs the first). `B > 1`: not aliased, the reader stages block `b + 1` while block `b` is untilized and stored (the alias would be a second producer on live pages). `Rw < R` only where the whole-block plan does not fit (`SHARD_STAGE_WINDOW`): the most rows that fit among the divisors of `R`, so every hand-over is a whole window and a ring of `Rw * Wb` never wraps inside one. |
| stat CBs (`cb_handoff_out`, `cb_bcast_in`, `cb_gather`, `cb_work_a`, `cb_work_b`, `cb_group_spread`, selectors) | unchanged counts | unchanged | unchanged | stat format: bfloat16 instead of float32 for a bfloat16 input under an fp32 DEST whose plan does not fit (`SHARD_STAT_PAGES_BFLOAT16`) | unchanged | unchanged | unchanged | Audit 2 (page narrower than the accumulator), accepted: the output is bfloat16 and the result has the precision of the op's bfloat16 statistics (measured rms against torch 0.0039, the default bfloat16 call 0.0042 to 0.0052). Not applied to a float32 input: its output would lose the precision the caller asked for, and it would still not fit (below). |
| cb_group_spread (a shard that ends inside a group period) | `Wb` lane-membership tiles: the block is the one period, cut short (as the interleaved C % 32 != 0 case of Refinement 13) | `Wb` | `{cols: spans -> Wb}` | stat format | reader | compute | whole kernel (root) | Replaces a refusal; needs at most 32 groups per shard (one lane of the group-space tile each). |

Measured on the plan (probe_037), per core:

| Call | Before | As built |
|------|--------|----------|
| [1,1,16384,640] bfloat16 ROW_MAJOR, 8 x 8 block shards of 2048 x 80, G 32 | 1.20 MB (shard 0.33, tile block 0.39, staging 0.39), refused | staging window of 32 of 64 tile rows, fits |
| [1,1,4096,1920] bfloat16 ROW_MAJOR, 8 x 8 block shards of 512 x 240, G 32, fp32 DEST | over (float32 stat rings 88 tiles of 4096 B on top of three blocks), refused | staging window, fits |
| [1,1,512,800] bfloat16, 8 height shards of 64 x 800, G 16, fp32 DEST | 1.44 MB (325 stat tiles of 4096 B), refused | bfloat16 statistic pages, fits |
| [1,1,512,800] float32, same shards | 1.74 MB, refused | still refused (Refinement 14b): the per-column stat row tiles are 13 `Wb` = 325 tiles on the root, 1.33 MB as float32 and 1.09 MB with the two blocks even as bfloat16 pages with the packed solve |

Data-movement budget: DRAM crossings per tensor unchanged (a resident shard crosses nothing). Padded sticks: the same L1 -> L1 stick copies, issued a window at a time. No cross-core traffic added.

## Refinement 13b (spread exchange: a group period cut into channel chunks), as built

Straddling groups whose period is too wide for one combine group (the period is the whole width when C / G never realigns with the tile columns, or when C is not a multiple of 32). The plan (`SPREAD_EXCHANGE`, `_select_plan`) then cuts the period into `spread_peers` equal channel chunks, each a combine group of its own as for any channel chunk, so `Wb` in every row above is the chunk width, and `S` (the membership tiles) is the chunk's columns. Chosen only where no plan of whole periods fits L1; the chunk count is the fitting one with the most cores (fewest chunks among equals).

Two CBs added (rows above), 3 + 3 Kp stat tiles per core, allocated last (no other CB address moves) and only on such plans. One semaphore added (`SEM_SPREAD`).

| Cell | One chunk | As built |
|------|-----------|----------|
| (1,1,2048,1000) bfloat16, G 8 | 1.15 MB, refused | 2 chunks of 16 columns, 55 cores each (110 cores), 641 KB |
| (1,1,2048,900) float32, G 4 | 2.09 MB, refused | 29 chunks of 1 column, 3 cores each (87 cores), 240 KB |
| (1,1,2048,992) bfloat16, G 8 (C a multiple of 32, period = width) | refused | 31 chunks of 1 column (93 cores), 121 KB |

Data-movement budget of such a plan: DRAM crossings per tensor unchanged (input 1, output 1). Cross-core, added per block and per root: 2 rounds (pivot: 1 run, statistics: 2 runs), each run one 32-element row (two 16-element writes) to each of the `spread_peers` roots of the period, i.e. `3 * spread_peers^2` rows of 64 B (bfloat16 statistics) or 128 B per period and sample, and `2 * spread_peers^2` semaphore increments. On the float32 cell: 2523 rows, 323 KB, against 2 x 7.4 MB of DRAM traffic.

Not taken: the cheaper inventory trims of the refinement's list (root-only CBs, `Kt = 1`). They bring the bfloat16 cell to 499 of 512 tiles on half the cores and leave the float32 cell at 1.1 MB on a worker (the four stat rings alone are 232 of 256 tiles), so they were not a base to build on.

## Refinement 12 (perf: banked split), as built

A second work split of the regime `resident_row_split`, chosen by the plan (`BANKED_SPLIT`, `_banked_plan`) for an interleaved input of one sample whose tile columns are the DRAM banks (`tensor_cols_tiles` = number of banks, so page (row, col) lies on bank col), with whole tile rows, groups inside a tile column and at least a grid column of tile rows. Every core owns ONE tile column (`Wb = 1`); the cores of a tile column are one column of the grid on that bank's side of the chip (`_banked_columns`, read off `device.get_optimal_dram_bank_to_logical_worker_assignment` for the write NoC); a combine group is one such column of `grid_y` cores, with its own root. A core's block is `num_slots` slots of `block_rows_tiles` rows each, the slots being the row ranges the cores of the one-chunk row split own (per-core runtime argument `num_slots`, compile-time `row_slots` / `slots_nominal` / `gather_rows`).

No CB added, merged or deleted. Resized (rows above):

| CB | Row split | Banked split | Why |
|----|-----------|--------------|-----|
| `cb_input_tiles` / `cb_centred_tiles` | `R * Wb` | `R * Sn` | the block is slots x rows; it stays resident as before |
| `cb_output_tiles` | 16 pages (8 store batches) | the whole block, `R * Sn` | the cores of a bank queue on one link and the upstream ones are served last; with the block normalised ahead they only have to write (measured: 8 batches 44.0 us, 16: 43.0, the block: 41.2) |
| `cb_handoff_out` | `2 * Wb` | `Hn = 2 * Sn` | the moment hand-over is one pair of rows per slot |
| `cb_bcast_in`, `cb_work_a`, `cb_work_b` | `2 * Wb` | `Hn` | one nominal count for the rendezvous CBs and the work rings (their pushes, pops and ring remainders are written against it). `cb_bcast_in` only ever holds `2 * Wb = 2` valid pages and the work rings one chunk; sizing them separately would save `3 * (Hn - 2)` pages (about 150 KB on the flagged case) and was not done: the plan is at 0.45 of the L1 budget |
| `cb_gather` | `2 * Kt * Wb`, `Kt = ceil(110 / 32)` | the same formula with `Wb = 1`: 8 pages per root instead of 64 | the gather rows are the same 110 ranges per column |
| `cb_row_pack`, `cb_row_unpack` | `Rs` each | not allocated | one column: the solve is not packed |

Footprint, flagged case (1,1,16384,256) bf16, `R = 5`, `Sn = 13` (most tiles of a block: 55), `Hn = 26`: 2 x 55 block pages + 1 pivot + 2 affine + 1 scaler + 2 spread + 4 x 26 + 8 gather pages of 2048 B + 7 credits of 32 B = 467168 B per core (budget 1048576).

Data-movement budget, banked split: DRAM crossings per tensor unchanged (input once plus the pivot row tile of each root, 8 tiles; output once; weight / bias one stick each per root). What changed is where they go: every read and write of a core is on ONE bank, and no NoC link carries two banks. Cross-core traffic: the same moment rows as the row split (4 unicasts of 16 elements per slot, i.e. per range and column), to the root of the core's own grid column; one pivot multicast of 1 row tile and one scale / shift multicast of 2 row tiles per root (8 roots).

## Refinement 10 (perf: the idle DRAM between load and store), as built

One CB added: `cb_load_credit` (row above; `ceil(Wb / stream_cols)` pages of 32 B, only on plans whose load is throttled; 128 B per core on the flagged case, nothing on any plan that is not streamed). No other CB added, resized, merged or deleted. What changed in how existing ones are used:

- `cb_handoff_out`, moments payload: handed over chunk by chunk, `[sum(d) x chunk columns][sum(d*d) x chunk columns]` per chunk of `moment_chunk_cols` columns (per core: `stream_cols`, or the whole block on the core that masks a padded tail). Same `2 * Wb` pages, same producer (compute) and consumer (writer), still popped once by its nominal count. The writer waits for a chunk's rows and issues their scatter writes while the next chunk is computed; the barrier and the one semaphore increment stay at the end. A block that is one chunk has the layout of earlier refinements. A solo core (compute is producer and consumer) keeps `[stat][slot]`.
- `cb_work_a`, second-moment tiles: reduced into the hand-off per chunk instead of once after the last chunk (the ring still advances by `Wb` pages per block and is returned to its base once).

Data-movement budget: DRAM crossings per tensor unchanged (input once plus the root's pivot rows; output once). Cross-core traffic unchanged in bytes and in transaction count (`4 * Wb` unicasts of 16 elements per core); only their timing moved (a chunk's rows leave when the chunk is done). The load throttle changes when reads are issued (a chunk's reads wait for the credit of the chunk `LOAD_AHEAD_CHUNKS = 2` before it, behind one extra barrier per throttled chunk), not which or how many.

## Refinement 9 (perf: fixed work of small configurations), as built

No CB added, resized, merged or deleted; the footprint and the L1 predicate are unchanged. What changed is who touches three of them:

- `cb_scaler`: produced by the writer kernel on a root core and by the reader on a worker core (compile-time `writer_builds_scaler = is_root` in both kernels, so one producer per core). Consumer unchanged (compute).
- `cb_bcast_in`, solo combine only (`plan["solo_group"]`: a combine group of one core, bfloat16 statistics): produced AND consumed by the compute kernel (pivot rows and scale / shift rows are packed straight into it); the writer does not touch it. Still one producer, one consumer. Why it is not merged with `cb_handoff_out` there: the pivot is held in `cb_bcast_in` through centre while the moments are packed into `cb_handoff_out`, so the two lifetimes overlap.
- `cb_handoff_out`, solo combine only: produced and consumed by the compute kernel (the moment rows; the solve copies them into `cb_work_a` in tensor column order). The writer does not touch it.
- `cb_gather`, solo combine only: allocated and unused (`2 * Wb` stat pages, 4-8 KB per tile column). Not dropped from the inventory: the allocation order is one list for every plan, and no solo plan is near the budget. A lever if one ever is.

Data-movement budget: DRAM crossings per tensor unchanged (input once, plus the root's pivot rows once; output once). Inside a solo core the two self-multicasts (`2 * Wb` stat tiles each), the `4 * Wb` scatter writes and the gather's zero fill are gone: nothing of the combine crosses the NoC there. On the interleaved regime a block of at most `load_batch_tiles` tiles is issued together with the pivot rows, ahead of the constants (same reads, same barrier count).

## Refinement 7 (perf: streamed block), as built

- Inventory unchanged: no CB added, resized or removed, in any regime. The footprint and the L1 predicate are the ones of Refinement 5.
- What changed is who holds the resident block when. Streamed (a loaded bfloat16 block of a sample of at least `STREAM_MIN_SAMPLE_TILES` tiles): the reader pushes `cb_input_tiles` a chunk of `stream_cols` columns at a time; a chunk's centred tiles are pushed to `cb_centred_tiles` (same pages, transform in place) and popped once its two moments are taken; `normalize_block` then reads the block through `cb_input_tiles`, which is popped at the end of the block as before. Not streamed (float32 input, resident shard, small sample): one chunk, `cb_centred_tiles` popped after normalize, as in Refinement 5.
- The second moments of the chunks collect in `cb_work_a` (`Wb` pages of its `2 * Wb`), reduced once after the last chunk, so the tail mask's ring revolution (only on a core that takes its block as one chunk) still finds `cb_work_a` empty.
- Data-movement budget: unchanged (input 1 crossing + the pivot rows, output 1 crossing). Only the issue order of the load changed: chunks of whole columns from the stagger column, bank order (rows outer) inside a chunk.

## Refinement 5 (perf: packed solve), as built

- Two CBs added (`cb_row_pack`, `cb_row_unpack`, `Rs = min(Wb, 32)` stat tiles each, only when the solve is packed), one resized (`cb_affine_rows`: `2 * Wb` -> `2 * Ps` pages). This holds in every regime (interleaved, `shard_resident`, the ROW_MAJOR legs): the root-side CBs are the common tail of `cb_inventory`. Net change per core when packed: `+ 2 * Rs * T_stat - 2 * (Wb - Ps) * T_aff`; for bfloat16 statistics and a bfloat16 affine with `Wb <= 32` that is `+ 2` tiles (4 KB). Not packed (float32 statistics, `Wb = 1`): inventory byte-identical to Refinement 4.
- Reuse checked before adding: the packed statistics, the solved scale / shift and the unpacked rows all live in the existing work rings and in `cb_handoff_out` (pack `cb_work_b -> cb_work_a` or the reverse, solve `cb_work_a -> cb_work_b`, unpack `cb_work_b -> cb_handoff_out`); no block-sized or `Wb`-sized buffer was added. The selectors are constants a matmul needs as a CB operand; the stick staging aliases the selector region (disjoint lifetime: the sticks are copied out before the selectors are written).
- Both selector CBs are root-only and allocated on every core (address identity), like the other root-only constants.
- Data-movement budget: unchanged (no tensor crosses DRAM more or fewer times; the weight / bias sticks are read once as before, then copied inside L1 by `4 * Wb` self-aimed NoC reads instead of a CPU half-stick loop).

## Refinement 3 (perf: data movement), as built

- Inventory unchanged in count and formats. One capacity changed its definition: `cb_output_tiles` holds `output_window_tiles = min(R * Wb, OUTPUT_DEPTH_BATCHES * store_batch_tiles)` pages (`STORE_BATCH_TILES_MAX` 8 -> 2, `OUTPUT_DEPTH_BATCHES` 2 -> 8). On the flagged case that is the same 16 pages (432128 B per core, unchanged). A block smaller than 16 tiles now caps the window at the block; a block whose tile count had no divisor in 5..8 gets up to 16 pages where it had fewer (at most +14 pages; the full golden suite stays inside the predicate).
- The batch quanta no longer have to divide the block: the reader pushes the block once, and the writer wraps its linear read of the output ring by hand.
- Data-movement budget: bytes and DRAM crossings per tensor are unchanged (input 1 + pivot rows, output 1). What changed is the ORDER the crossings are issued in: the load is issued rows-outer / columns-inner from a per-core stagger column, and `normalize_block` / `store_block` walk the columns from the same stagger column, so the cores of the grid are spread over the DRAM banks instead of all on one bank at a time.
- Measured (Blackhole 11 x 10, device kernel duration): (1,1,16384,256) bf16 102.7 -> 91.2 us; (1,1,65536,128) bf16 169.8 -> 134.1 us. Stubbed-payload breakdown of the flagged case after the change: all payloads stubbed 25.6 us, DRAM reads +9.6 us (19 before), DRAM writes +28 us (32 before), eltwise compute about 27 us.

## Implementation notes (Phase 0, as built)

- Inventory unchanged: the twelve CBs above, same capacities, same formats. No CB was added, resized, merged or deleted.
- float32 input: `centre_block` takes `x - pivot` in DEST (SFPU) instead of on the FPU, because FPU operands carry a 10-bit mantissa (TF32) and the spread of a group with a large mean would be lost. No extra buffer: the pivot row is broadcast into a second DEST slot.
- Measured device kernel duration (Blackhole, 11 x 10 grid, `scripts/run_safe_pytest.sh --profile`): (1,1,16384,256) bf16, 110 cores, 5 tile rows per core: 103 us (native reference 386 us); (1,1,65536,128) bf16, 110 cores: 169 us; (1,1,1024,256) fp32, 32 cores: 38 us.

## Regime `shard_resident` (Refinement 2)

HEIGHT_SHARDED / BLOCK_SHARDED TILE input, TILE output in the same shard grid. `R` = shard height in tiles, `Wb` = shard width in tiles (the channel chunk; the whole width for HEIGHT shards), `Kt = ceil(cores_per_sample / 32)` with `cores_per_sample` = the shards one sample spans along the rows. Rows of the table above that are not listed here are unchanged (same capacity formula in the new `Wb`, same producer / consumer, same sharing decision).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_input_tiles | `R * Wb` = the input shard, **no allocation**: backed on the shard (`ttnn.cb_descriptor_from_sharded_tensor`), row-major | `R * Wb` | `{sample: 1 block, rows: spans -> R, cols: spans -> Wb}` | input dtype | reader (credit only, one push of the block) | compute | call | Shares the input shard with `cb_pivot_src_tiles`. Not shared with `cb_centred_tiles` here: the call is not in place, so the caller's input shard is read only (apart from the padding rows noted below). |
| cb_pivot_src_tiles | second id on the input shard, **no allocation**: the pivot rows are the shard's first `pivot_rows_tiles * Wb` tiles | same | `{rows: spans -> pivot_rows_tiles, cols: spans -> Wb}` | input dtype | reader (credit only, root) | compute | publish_pivot (root) | Shares with `cb_input_tiles` (pattern: alias, same bytes read twice). A separate id because `cb_input_tiles` is tagged `UnpackToDestFp32` for a float32 input and the pivot reduce reads through SrcA. The Phase 0 pivot copy is gone. |
| cb_centred_tiles | `R * Wb` = the output shard, **no allocation** | `R * Wb` | `{rows: spans -> R, cols: spans -> Wb}` | output dtype (= input dtype) | compute | compute | centre -> normalize | Shares the output shard with `cb_output_tiles` (pattern: pack into the destination, then transform in place). |
| cb_output_tiles | second id on the output shard, **no allocation** | `R * Wb` | `{rows: spans -> R, cols: spans -> Wb}` | output dtype | compute (normalize, in place, lockstep with the pops of `cb_centred_tiles`) | writer (credit only, one wait / pop of the block) | normalize -> end | Shares with `cb_centred_tiles`. The Phase 0 output window (`OUTPUT_DEPTH_BATCHES * store_batch_tiles`) is gone: nothing is written over the NoC. |

Footprint (the predicate counts the two shards: they are L1 of the same cores):

```
l1_bytes_per_core =
      R * Wb * T_in                                  # input shard   (caller's tensor)
    + R * Wb * T_out                                 # output shard  (the op's result)
    + 2 * Wb * T_aff + 2048 + S * T_stat             # affine rows, scaler, spread constants
    + (8 + 2 * Kt) * Wb * T_stat                     # hand-off, bcast, work a/b, gather
    + [H*W % 32 != 0] * T_in                         # tail mask
```

CB bytes the op allocates itself are the last three lines only. Evaluated (`plan_gen_group_norm`, measured on device shapes):

| Shape, shards, dtype / DEST | `R x Wb` | `Kt` | `l1_bytes_per_core` | of which shards |
|-----------------------------|----------|------|---------------------|-----------------|
| (1,1,1024,512) BLOCK [128,128] 4x8, bf16 16-bit | 4 x 4 | 1 | 169984 | 65536 |
| (1,1,1024,512) BLOCK, fp32 | 4 x 4 | 1 | 337920 | 131072 |
| (1,1,4096,640) BLOCK [512,160] 4x8, bf16 16-bit | 16 x 5 | 1 | 462848 | 327680 |
| (1,1,4096,640) BLOCK, fp32 | 16 x 5 | 1 | 923648 | 655360 |
| (2,1,256,320) BLOCK COL_MAJOR [128,160] 4x2, fp32 | 4 x 5 | 1 | 432128 | 163840 |
| (1,1,4096,256) HEIGHT [128,256] 8x4, fp32 | 4 x 8 | 1 | 665600 | 262144 |

Worker-side share of root-only buffers, re-checked (verifier note of Refinement 2): `cb_pivot_src_tiles` no longer costs anything. `cb_affine_rows`, `cb_group_spread`, `cb_gather` remain on every core for address identity: `(2 + 2 * Kt) * Wb + S` pages (25 pages, 51-102 KB, on the (.., 640) block shards). Every sharded golden / unit shape is inside the 1 MB predicate with both shards counted (largest: 924 KB, of which 655 KB is the two shards), so the share was not shrunk; it is the first thing to shrink (allocate the three on the root ranges after the common CBs) if a larger fp32 shard asks for it.

Padding rows of the input shard: when a sample has a single tile row and `H*W % 32 != 0`, the root zeroes the padding rows of its pivot tiles in place (they are the input shard's own padding rows, of undefined content; no logical element of the input changes). Every other case leaves the input shard bit-identical (unit test `test_the_input_shard_is_left_untouched_and_the_call_repeats`).

### Data-movement budget, `shard_resident`

| Tensor | DRAM / NoC crossings | Why that many | Cross-core traffic added |
|--------|----------------------|---------------|--------------------------|
| input | 0 | The shard is the block: consumed in L1 where it lies, three passes (pivot rows on the root, centre) read it through CB ids on the shard. No `TensorAccessor` is bound to it (the reader's accessor slot is empty) | none |
| output | 0 | Centred into the output shard, normalised in place there; the writer only takes the credit. No accessor is bound to it | none |
| weight, bias | 1 per combine group (the root of each (sample, channel chunk) reads its chunk's `Wb` sticks) | Reuse-shared along the rows | carried by the scale / shift multicast |
| pivot, moments, scale / shift (derived) | 0 | as built | per group: 1 multicast of `Wb` row tiles, `4 * Wb` 16-element unicasts per core, 1 multicast of `2 * Wb` row tiles |

Combine groups: HEIGHT shards, one group per sample (the shards of the sample in the spec's orientation, wrapping grid rows / columns); BLOCK shards, one group per (sample, channel chunk): a run of a grid column (ROW_MAJOR: chunks along x, rows along y) or of a grid row (COL_MAJOR). The root is the shard holding the sample's first rows. `plan["groups"]` lists them.

Known cost of the row-major block (finding for the perf rounds): the second moment runs one `eltwise_chain` per channel column of the shard (`Wb` chain setups per block instead of 1), because a column of a row-major block is a strided run and the chain's strided walk steps the stride on its outer index only. Every other walk is one helper call over the whole block, as in `resident_row_split`.

## ROW_MAJOR legs of `shard_resident` (Refinement 4)

A sharded input and / or output may be ROW_MAJOR; the math stays on tiles, so the shard is tilized after load and untilized before store inside the same program. `R`, `Wb`, `Kt` as above; `Wb = ceil(shard width / 32)`. "Tile block" = the `R * Wb` tiles the centring, both moments and the normalize work on. Rows not listed are unchanged. Inventory-before-solve, in the order of the reuse patterns:

- ROW_MAJOR in, TILE out: the tilize packs **into the destination** (the output shard is the tile block); centre and normalize then transform it in place. No buffer added.
- ROW_MAJOR out: an untilize is not done in place (it reads tile `t` of a row while writing rows that overlap tile `t + 1`), and the output shard must end as rows, so the tile block cannot be the output shard. It is ONE block of the op's own; centre packs into it (or the tilize does), normalize transforms it in place, the untilize packs into the destination. One block added, no second one.
- inplace: the output shard is the input shard; the tilize has consumed every row before the untilize writes the first.
- Shard width not a multiple of 32: the tilize / untilize LLK walk rows of whole tiles (row stride `32 * Wb` elements), which a `W`-element stick is not. The sticks are staged in one zero-padded block; the input staging and the output staging have disjoint lifetimes and alias one allocation.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_input_sticks | `R * Wb` pages of one tile's bytes (32 rows x `Wb` tile columns per tile row) = the input shard, **no allocation**; padded sticks: the staging block (below) | `R * Wb` | `{sample: 1 block, rows: spans -> R, cols: spans -> Wb}` | input dtype, row-major rows (`UnpackToDestFp32` for float32: lossless tilize) | reader (credit only; padded sticks: `32 * R` L1 -> L1 stick copies) | compute (tilize_block) | load -> tilize | In-place call: shares the shard with `cb_output_sticks` (disjoint lifetimes). Not the tile block: a tilize is not done in place. |
| cb_input_tiles (ROW_MAJOR in) | id on the tile block, **no allocation of its own** | `R * Wb` | as above | input dtype | compute (tilize_block) | compute (centre) | tilize -> end of block | Shares the tile block with `cb_centred_tiles` (in place, lockstep, as in `resident_row_split`) and `cb_pivot_src_tiles`. |
| cb_pivot_src_tiles (ROW_MAJOR in) | id on the tile block: its first `pivot_rows_tiles * Wb` tiles | same | `{rows: spans -> pivot_rows_tiles}` | input dtype | compute (the tilize; read `NoWaitNoPop` after a wait on `cb_input_tiles`) | compute (root) | publish_pivot | Alias of the first tiles of `cb_input_tiles`; a separate id for the same reason as in Refinement 2 (`UnpackToDestFp32` on `cb_input_tiles`). |
| tile block (ROW_MAJOR out) | `R * Wb`, **own allocation**; ids `cb_centred_tiles`, `cb_normalized_tiles` (+ `cb_input_tiles`, `cb_pivot_src_tiles` for a ROW_MAJOR input) | `R * Wb` | `{rows: spans -> R, cols: spans -> Wb}` | output dtype | compute | compute | centre -> untilize | Why not the output shard: see above (untilize is not in place). Why not smaller: with a TILE input or a tile-wide ROW_MAJOR non-in-place call the centred tiles could live in the output shard and only a window of rows be staged (normalize `k` tile rows -> untilize them back over the same bytes); that is the lever under L1 pressure, not built: every golden / unit shape fits with the whole block (largest 797 KB), and the whole block is one normalize pass + one untilize pass instead of `R / k` of each. |
| cb_normalized_tiles | id on the tile block | `R * Wb` | as above | output dtype | compute (normalize, in place) | compute (untilize_block) | normalize -> untilize | Shares with `cb_centred_tiles` (transform in place). Takes the role `cb_output_tiles` has for a TILE output; the writer never sees it. |
| cb_output_sticks | `R * Wb` tile-size pages = the output shard, **no allocation**; padded sticks: the staging block | `R * Wb` | as above | output dtype, row-major rows | compute (untilize_block) | writer (credit only; padded sticks: `32 * R` L1 -> L1 stick copies) | untilize -> end | In-place call: an id on the input shard. Padded sticks: aliases `cb_input_sticks` on the staging block (pattern 3: the tilize has popped every input row before the untilize reserves). |
| staging block (padded sticks only) | `R * Wb` tile-size pages, **own allocation**, ids `cb_input_sticks` + `cb_output_sticks` | `R * Wb` | as above | input dtype | reader / compute | compute / writer | load -> tilize, untilize -> store | One allocation for both directions. Why it exists: the LLK row stride. Why not the tile block: tilize / untilize are not in place. |
| cb_input_shard, cb_output_shard (padded sticks only) | the shards, `32 * R` pages of one stick, **no allocation**; one descriptor with both ids for an in-place call | - | - | sticks | - | - | call | Ids only: the address the reader copies from / the writer copies to. No kernel waits on them. |

Footprint: the Refinement 2 closed form with the shard terms `R * Wb * T` replaced by the shard's own bytes (`32 * R * W * elem` for padded sticks; one shard only for an in-place call), plus `[ROW_MAJOR out] * R * Wb * T_out` (tile block) and `[padded sticks] * R * Wb * T_in` (staging). Single source as before: `cb_inventory(...)`, now 5-tuples (pages, dtype, ids, backing, page bytes).

| Shape, shards, legs, dtype | `R x Wb` | `l1_bytes_per_core` | of which shards |
|----------------------------|----------|---------------------|-----------------|
| (1,1,4096,256) HEIGHT [128,256], TILE -> ROW_MAJOR, bf16 / fp32 | 4 x 8 | 399360 / 796672 | 131072 / 262144 |
| (1,1,2048,64) HEIGHT [256,64], ROW_MAJOR in place, bf16 / fp32 | 8 x 2 | 120832 / 239616 | 32768 / 65536 (one shard) |
| (1,1,1024,48) HEIGHT [128,48], ROW_MAJOR -> ROW_MAJOR, padded sticks, bf16 / fp32 | 4 x 2 | 112640 / 223232 | 24576 / 49152 |
| (2,1,256,320) BLOCK COL_MAJOR [128,160], ROW_MAJOR -> TILE, bf16 / fp32 | 4 x 5 | 217088 / 432128 | 81920 / 163840 |

### Data-movement budget, ROW_MAJOR legs

| Tensor | DRAM / NoC crossings | Why that many | Cross-core traffic added |
|--------|----------------------|---------------|--------------------------|
| input | 0 DRAM, 0 accessor. Tile-wide sticks: 0 NoC (tilized from the shard where it lies). Padded sticks: 1 pass of `32 * R` self-aimed L1 -> L1 reads into the staging block | row stride of the tilize LLK | none |
| output | 0 DRAM, 0 accessor. Tile-wide sticks: 0 NoC (untilized into the shard). Padded sticks: 1 pass of `32 * R` self-aimed L1 -> L1 reads from the staging block | same | none |
| weight, bias, derived | unchanged | | unchanged |

Compute passes over the block added by the legs: +1 (tilize) for a ROW_MAJOR input, +1 (untilize) for a ROW_MAJOR output; each is one helper call over the block. On the root the tilize is two calls (the pivot rows, then the rest) so that the pivot multicast, which gates the whole group, leaves after `pivot_rows_tiles` tile rows instead of after the block.

Padding lanes (shard width not a multiple of 32): zero in the staging block, so the pivot, both moments and the output of those lanes are 0 and they belong to no group of the tensor (the plan requires whole groups per shard and a group structure that repeats per tile column inside the block; packed weight / bias sticks are zero there by the native packing).

## Compact statistics of `shard_resident` (Refinement 14b)

Plan key `compact_stats` (knob `SHARD_COMPACT_STATS`, default `"fallback"`: only where no other plan of the shard
fits L1). Holds for a resident shard of whole group periods of straddling groups. `Wb` = block width in tiles,
`Gc` = group periods of a block (`group_cols`), `P = ceil(Wb / 32)` packed tiles per statistic, `Kt` gather tiles
per column. The block rows (input shard, tile block / output shard, staging) are those of the tables above; the
rows below replace the statistic rows of the per-column plan.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_handoff_out | `H = max(Wb, 2 * Gc)` (was `2 * Wb`) | `Wb` | `{cols: spans -> Wb, stats: batches -> 1 at a time}` | stat dtype | compute | writer | root: pivot rows; every core: `2 * Gc` group-space moment tiles; root: e rows, then s rows | Not shared: the writer reads it while the compute kernel fills the work rings |
| cb_bcast_in | `H` (was `2 * Wb`) | `Wb` | `{cols: spans -> Wb}` | stat dtype | writer (unpacked rows) | compute | pivot rows: centre + moments; scale rows: normalize | Not shared with `cb_handoff_out`: the pivot rows are live while the moments are handed over |
| cb_work_a | `H` (was `2 * Wb`) | `Wb` | `{cols: spans -> Wb}` | stat dtype | compute | compute | root pivot reduce; d*d tiles; root: scaled group tiles | Shares nothing: live with `cb_work_b` in the moments |
| cb_work_b + cb_shift_rows | `H`, one allocation, two ids (was `2 * Wb` + the shift half of `cb_bcast_in`) | `Wb` | `{cols: spans -> Wb}` | stat dtype | compute (moment rows, gathered group sums, expanded shift tiles); writer (shift rows) | compute | moments; root solve; normalize | Alias, transform in place: the shift rows land on the pages of `cb_work_b` and are expanded there (tile i is unpacked before it is packed). Lifetimes: `cb_work_b` is empty from the moment hand-over to the scale / shift rendezvous |
| cb_group_spread | `Wb / Gc` membership tiles (unchanged), now built on every core | all | `{cols: spans -> period}` | stat dtype | reader | compute (held) | kernel | Not shared: a constant read by every contraction and expansion. bfloat16 0/1 pages would halve it; not needed to fit |
| cb_gather | `2 * Kt * Gc` (was `2 * Kt * Wb`) | all | `{cores: spans -> gather_rows, periods: spans -> Gc}` | stat dtype | writers of the group (one group-space row each) | compute (root) | combine | Not shared: written by other cores while the root works |
| cb_affine_rows | `2 * P` packed tiles + `ceil(2 * Wb / 32)` staging pages (was `2 * Wb`) | `2 * P` | `{cols: spans -> Wb on the rows of P tiles}` | affine dtype | reader | compute (root solve, held) | kernel | Staging pages are in the same CB (sticks are whole in DRAM, a tile row is two face rows) |
| cb_packed_in + cb_packed_out | `2 * P`, one allocation, two ids | `2 * P` | `{stats: spans -> 2, cols: spans -> Wb on rows}` | stat dtype | writer (packed e, s rows) / compute (scale, shift) | compute / writer | root: scale / shift rendezvous; also the writer's staging of the packed pivot | Alias, transform in place: the solve chain reads tiles i and P + i and packs them back |
| cb_packed_landing | `2 * P` | `2 * P` | same | stat dtype | multicast | writer (never pushed) | a rendezvous | Not shared with `cb_packed_in`: on the root the multicast source and its own landing are live together |

| Shape, shards, dtype / affine dtype | `R x Wb` | per-column plan | compact plan | of which shards / tile block |
|-------------------------------------|----------|-----------------|--------------|------------------------------|
| (1,1,512,800) HEIGHT [64,800] 8x1, fp32 / fp32, TILE or ROW_MAJOR in place | 2 x 25 | 1742848 (refused) | 964608 | 409600 |
| same, fp32 / bf16 | 2 x 25 | 1640448 (refused) | 956416 | 409600 |

Not covered: the same shard ROW_MAJOR -> ROW_MAJOR out of place holds three blocks (614400 B) and is 1169408 B
compact. No native test calls it.

### Data-movement budget, compact statistics

| Tensor | DRAM / NoC crossings | Why that many | Cross-core traffic added |
|--------|----------------------|---------------|--------------------------|
| input, output | unchanged (0) | | none |
| weight, bias | unchanged (1 per combine group) | | carried by the scale / shift multicast |
| pivot | 0 DRAM | | per group: 1 multicast of `P` tiles (was `Wb`); per core `2 * Wb` 16-element L1 -> L1 copies to unpack, on the root `2 * Wb` more to pack |
| moments | 0 DRAM | contracted on the core that took them | per core `4 * Gc` 16-element unicasts to the root (was `4 * Wb`) |
| scale / shift | 0 DRAM | | per group: 1 multicast of `2 * P` tiles (was `2 * Wb`); per core `4 * Wb` L1 -> L1 copies to unpack, on the root `4 * Wb` more to pack |

## aten_group_norm Refinement 1: exact statistics (bfloat16 input, fp32 DEST; plan `exact_stats` / `exact_normalize`)

No byte is added to any plan: three ids on existing pages, one existing CB re-tagged, and one changed lifetime. The
plans, their regimes and their `l1_bytes_per_core` are unchanged (checked on the R1 cells and the SDXL channels-last
shapes, e.g. (2, 4096, 960) G 32 still 956416 B against 1048576). Data movement is unchanged too: the same DRAM
crossings per tensor, the same rendezvous payloads (float32 row tiles, as before).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_work_a_fp32 | `Hn`, **no allocation**: id on the pages of `cb_work_a`, tagged `UnpackToDestFp32` | workers: one chunk of second-moment rows; root: the statistic rows of the exact spread | `{cols: spans -> Wb}` | stat format (float32) | compute (moments: the d*d chain packs into it; root: read only) | compute (the SFPU column sum of the second moment; the root's split / sum passes and the solve read through it, caller-managed) | moments (workers and root, its own pointers, back at the base at the end of the block); root: solve | Alias of `cb_work_a`: the same bytes, read without the FPU's operand registers. Lifetimes disjoint from the primary id's (pivot work before the moments, solve work after); both ids are at their base between uses. Why not a CB of its own: same pages, disjoint lifetime; the widest plans have 92 KB free. |
| cb_work_b_fp32 | `Hn`, **no allocation**: id on the pages of `cb_work_b`, tagged `UnpackToDestFp32` | root: the split / sum passes of the exact spread | `{cols: spans -> Wb}` | stat format | compute (via the primary id) | compute (caller-managed CopyTile) | root: inside the solve | Alias of `cb_work_b`, read without SrcA / SrcB. |
| cb_scale_shift_fp32 | `Hn` (or `2 Hn` streamed two pass), **no allocation**: id on the pages of `cb_bcast_in`, tagged `UnpackToDestFp32`; never pushed or popped | `2 * Wb` (scale rows, shift rows) | `{rows: row 0 broadcast, cols: spans -> Wb}` | stat format (float32) | writer (the scale / shift rendezvous into `cb_bcast_in`) | compute (normalize: unary_bcast<Row> of an id unpacked to DEST is the unpacker's lossless 32-bit row broadcast) | scale / shift rendezvous -> end of the block | Alias of `cb_bcast_in`; `cb_bcast_in` stays the synchronisation id (wait / pop). Why not the full-tile shift ring of the native normalize (`cb_work_b`, `Wb` pages): the exact normalize needs scale too, and a per-block expansion into 2 Wb full tiles was measured no faster than the per-tile broadcast. |
| cb_gather (**re-tagged**) | `2 * Kt * Wb`, unchanged | unchanged | unchanged | stat format | writer | compute: the reduce over the cores now on the SFPU (`ReduceFp32Mode::Accurate`), so the CB is tagged `UnpackToDestFp32` (its only consumer) | unchanged | unchanged |
| cb_work_b (**changed lifetime**) | unchanged | exact normalize: nothing (no shift tiles); root: split / sum passes of the exact spread | unchanged | unchanged | compute | compute | root: solve only | The native normalize's shift tiles (`Wb` pages during normalize) are not built under `exact_normalize`. |

## aten_group_norm Refinement 2: the ATen entry (plan `affine_tiled`, `write_stats`)

weight / bias as (C,) TILE tensors: no CB added or resized. The root's reader takes row 0 of each tile (two face-row
reads of 16 elements, `half_stride` = the NoC DRAM read alignment apart in the staging) into the staging it used
for the packed sticks: the lower half of each `cb_affine_rows` tile (one row tile per column), 2 x 64 B of its
1024 / 2048 B (`static_assert`). Data movement: the same bytes as the packed sticks (32 elements per tile column and
operand, once per combine group), in two reads instead of one.

mean / rstd (return_stats=True only; `write_stats` off allocates nothing and the program is the out-only one):

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_stats_rows | `Hn`, **no allocation**: id on the pages of the work ring the solve does not read (`cb_work_b` under the exact spread, else `cb_work_a`; plan `stats_ring`) | `2 * Wb`: `[mean x Wb][rstd x Wb]` row tiles (row 0, tensor column order), pushed and popped as the nominal `Hn` | `{sample: 1 block, rows: reduced away, cols: spans -> Wb}` | stat format (float32) | compute, root (the mean chain ahead of the solve packs the mean half; the solve chain packs rstd from D1) | reader, root (one RISC load per owned group and statistic, then pop) | solve -> the reader's extraction; the compute kernel reclaims the ring (`reserve_back`) before the next block (and before normalize where that ring carries the shift tiles: `stats_on_work_b` without the exact normalize) | Alias of a work ring: empty from the spread to the end of the block (the other ring holds e, s for the solve). Why not a CB of its own: `2 * Wb` float32 row tiles (80 KB at Wb = 10) on every core, for 2 * Wb * 32 values. |
| cb_pivot_stats_fp32 | `Hn`, **no allocation**: id on the pages of `cb_bcast_in`, tagged `UnpackToDestFp32`; never pushed or popped | the pivot payload's `Wb` row tiles | `{cols: spans -> Wb}` | stat format | writer (the pivot rendezvous) | compute, root (mean = pivot + e, CopyTile into DEST) | pivot rendezvous -> the mean chain. The root keeps the pivot payload in `cb_bcast_in` until then (`root_keeps_pivot`; a worker pops it after centring as before, the streamed two pass keeps it anyway); its writer reserves `cb_bcast_in` for the scale / shift payload only after the solve's hand-off, which comes later | Alias of `cb_bcast_in`, read losslessly (a float32 pivot has 24 bits). Why not a copy: the pivot is still on these pages; only its pop moves. |
| cb_stats_stage | 1 page of `max(64, 2 * (Wv + Lb * 32) * Rb)` B: `Wv` = the most 32-group windows a root touches, `Lb` = landing blocks (the most blocks of an owner that gathers, 0 when none does), `Rb` = 32 output elements (64 B bfloat16) | the root's row images (`2 * Wv` rows), and on an owner its landing tiles (`2 * 32` rows per block, row `rank` from contributor `rank`) | `{sample: 1 block (landing: per block), groups: spans -> 32 per window}` | output dtype (bytes; never pushed) | reader, root (zeroes the row images over the NoC, then one RISC store per owned group and statistic; contributors' readers write landing rows over the NoC) | reader, root (NoC writes of the face rows to mean / rstd; an owner ORs its landing rows in first) | per block | Not shared: written by other roots over the NoC at any time after their own solve. Allocated on every core (address identity: a contributor writes the owner's landing at its own address). Bytes: 128 B on the R2 cells without a gather ((2, 320, 32, 32) G 32), 4224 B with one ((1, 512, 32, 32) G 32: 2 chunk roots; (1, 256, 128, 128) G 32 banked: 8 roots, 7 contributors). |

Plans: `write_stats` adds `cb_stats_stage` (128 B to 4.2 KB per block of landing) to `l1_bytes_per_core`, so a call
with statistics is planned against its own footprint (the same split wherever it fits; checked: the R2 cells and
the SDXL channels-last shapes keep their plans). `write_stats` also keeps the packed solve and the solo combine off
(both bfloat16 statistics only, i.e. never under the ATen entry's fp32 DEST).

### Data-movement budget, mean / rstd

| Tensor | DRAM / NoC crossings | Why that many | Cross-core traffic added |
|--------|----------------------|---------------|--------------------------|
| weight, bias ((C,) TILE) | 1 per combine group, as the packed sticks | row 0 of each of the group's tile columns, two 32 B (bfloat16) reads | none |
| mean, rstd | written once: row n % 32 of each (n / 32, window) tile by the window's owner, two 16-element face-row writes per statistic; the zero rows past the last sample once by that sample's owners | the tile's rows belong to different samples, i.e. different roots: disjoint 16-byte-aligned writes | per contributor and block: 2 row images (64 B bfloat16) to its owner's landing + 1 semaphore increment |

## aten_group_norm Refinement 3: the NCHW program (`aten_group_norm_nchw.py`), as built

A program of its own; none of the CBs above exist in it. Symbols: `n` = the core's run (tiles), `n_max` = the longest
run, `K` / `J` = the most group / channel segments of a run, `Wr` = the most weight / bias face-row reads of a run,
`Rm` = the most contributors of a root, `NG = N * G`, `St = ceil(N / 32) * ceil(G / 32)`, `p` = `prefix_tiles`.

Inventory decisions (Rule 3):

| Pattern | Applied |
|---------|---------|
| Fold into the accumulator | S1 and S2 accumulate in two fp32 DEST tiles across a whole group segment; one pair of float32 tiles per segment leaves DEST (not a d / d^2 tile per x tile). |
| Pack into the destination | normalize packs straight into `cb_out`; no normalized copy is held. |
| No buffer at all | No centred copy of x: d = x - p is re-formed in DEST by each pass (one SFPU subtraction). No pivot or scale / shift tiles: the five scalars of a channel are runtime SFPU constants from a 32-byte table entry. |
| Resident prefix | streamed: the L1 the ring leaves holds the run's first `p` tiles for both passes instead of being unused. |

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_x | `n_max` (resident) or `p` (streamed) | the held part of the run, re-read by normalize | `{flat tiles: spans -> min(n, p)}` | x dtype | reader | compute | load -> end of normalize (popped once) | Not shared: live for the whole kernel. |
| cb_x_ring | `STREAM_RING_BATCHES * LOAD_BATCH_TILES` = 64 (streamed only) | up to the ring | `{flat tiles: streams}` | x dtype | reader (pass 1, pass 2) | compute (one pop per tile) | per tile | Not merged into cb_x: cb_x is indexed and held, the ring is a FIFO popped per tile; one CB cannot be both. |
| cb_out | `OUTPUT_DEPTH_BATCHES * STORE_BATCH_TILES` = 16 | one store batch in flight, one being packed | `{flat tiles: streams}` | x dtype | compute | writer | per batch | Double buffer of the store batch. |
| cb_partials | `2 * 2` (resident) or `2 * K` (streamed) float32 tiles | 2 tiles per group segment | `{group segments: streams (resident) / spans -> K (streamed)}` | float32 | compute | reader | moments -> combine | Streamed: every segment's pair must fit, the reader takes none until it has pushed pass 1 (else compute and reader would wait on each other). |
| cb_pivots | 1 page of `4K` B (64 B aligned) | K words | `{group segments: spans -> K}` | float32 bits | reader | compute (read_tile_value) | load -> end of moments | Not shared with cb_coefs: produced at different moments (pivots before the run is loaded, coefficients after the combine). |
| cb_coefs | 1 page of `32 J` B | J entries `[p, e, rstd, w, b, -, -, -]` | `{channel segments: spans -> J}` | float32 bits | reader | compute (read_tile_value) | combine -> end of normalize | See cb_pivots. |
| cb_stage | 1 page of `64 (K + 2 Wr)` B, never pushed | the pivot face rows, then weight / bias rows | `{group segments: K rows; channels: Wr row pairs}` | x dtype (bytes) | reader (NoC reads) | reader | kernel start -> coefficient table | Reader scratch, 64 B slots for the DRAM read alignment. |
| cb_segs | 1 page of `16 K` B, never pushed | `[p, S1|e, S2|rstd, mean]` per group segment | `{group segments: spans -> K}` | float32 bits | reader | reader; its first entry is the record a contributor sends; a root's records go to its contributors and to core 0 | kernel | Reader scratch; the 16-byte entries are the NoC records (no staging copy). |
| cb_gather | 1 page of `16 max(1, Rm)` B, never pushed | one record per contributor | `{cores of a group: spans -> Rm}` | float32 bits | contributors' readers (NoC) | root's reader | combine | Written remotely: allocated on every core for address identity. |
| cb_result | 1 page of 64 B, never pushed | one record from the root | - | float32 bits | root's reader (NoC) | contributor's reader | combine | Written remotely, address identity. |
| cb_stats_inbox | 1 page of `16 NG` B (write_stats only) | one record per group | `{groups: spans -> NG}` | float32 bits | roots' readers (NoC) | core 0's writer | combine -> end | Written remotely, address identity (used on core 0 only). |
| cb_stats_tiles | `2 St` tiles (write_stats only), never pushed | the mean and rstd tile images | `{groups: spans -> St tiles}` | x dtype | core 0's writer | core 0's writer (NoC writes) | end of kernel | Allocated on every core with the rest (uniform CB layout); 4 KB on the SDXL cells. |

Footprint (bfloat16, weight + bias + statistics): (2, 320, 32, 32) 67.4 KB; (2, 320, 128, 128) 247.7 KB;
(1, 512, 256, 256) 664.9 KB (largest resident run, 298 tiles); streamed (1, 256, 512, 512) and (1, 128, 1024, 1024)
1047.8 KB with `p = 421`. Budget `L1_BUDGET_BYTES` = 1048576 (the engine's), re-chosen against the free L1 under
pressure.

### Data-movement budget, NCHW

| Tensor | DRAM crossings | Why that many | Cross-core traffic |
|--------|----------------|---------------|--------------------|
| x | resident: 1; streamed: 1 + (n - p) / n (prefix on), 2 (prefix off) | the statistics need every element of a group before any is normalized; the held prefix is not re-read | none |
| x, pivot rows | + 64 B per group segment of every run | each core takes the pivot from the group's first face row itself | none |
| weight, bias | 64 B per 16 channels a run touches, per tensor | row 0 of the (C,) TILE tiles | none |
| out | 1 | written as normalized | none |
| mean, rstd | 1 (core 0, whole tiles) | the (N, G) tiles are assembled from every root's records | per group: one 16 B record to core 0 + 1 semaphore increment; per contributor: one 16 B record to its root and one back, + 1 semaphore increment each |

## aten_group_norm Refinement 4: tile padding (NCHW) and the lanes program (`aten_group_norm_lanes.py`), as built

NCHW with padding: no CB added, resized or removed. The padded lanes are selected in DEST (moments: d = 0; affine:
y = 0); the logical group size L and the plane geometry are compile-time arguments.

The lanes program is a program of its own; none of the CBs above exist in it. Symbols: `U` = `unit_tiles` (the
largest unit), `Q` = `STREAM_RING_BATCHES * LOAD_BATCH_TILES` (streamed ring), `W` = `TABLE_DEPTH_WINDOWS` = 2,
`Gu` = groups of a unit (ROWS `min(G, ceil(32 * block_rows / (C/G)))`, COLS / GRID `G`), `Wr` = `ceil(C / 16)`
weight / bias face rows, `NG = N * G`, `St = ceil(N / 32) * ceil(G / 32)`, `Gt = ceil(G / 32)`, `T32` = a float32
tile (4096 B), `Tx` = an x tile.

Inventory decisions (Rule 3):

| Pattern | Applied |
|---------|---------|
| Fold into the accumulator | S1 and S2 accumulate lane-wise in two fp32 DEST tiles across a window (a tile row / column / group) and leave DEST once per window, reduced to row or column sums. |
| Pack into the destination | normalize packs straight into `cb_out`. |
| No buffer at all | No centred copy of x (d is re-formed in DEST); no full coefficient tiles in L1: a table carries only the 32 values the broadcast reads (column 0 or row 0); ROWS / COLS fold rstd * w into one table on the reader (3 tables per window, not 4). |
| Unit = whole statistics | No gather / scatter buffers: a unit's statistics are complete on its core. |

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_x | resident: `U`; streamed (ROWS / COLS): `min(U, Q)` | the unit (resident) / up to the ring | `{units: one at a time; tiles: spans -> U (resident) / streams (streamed)}` | x dtype | reader | compute | unit (resident: every unit pushes and pops all U pages, so it starts at the ring's base) | Not shared: live across both passes of a unit. |
| cb_out | `OUTPUT_DEPTH_BATCHES * STORE_BATCH_TILES` = 16 | one store batch in flight, one being packed | `{tiles: streams}` | x dtype | compute | writer | per batch | Double buffer of the store batch. |
| cb_pivots | `W` float32 tiles | one table per moment window (32 used words) | `{windows: streams}` | float32 (`UnpackToDestFp32`) | reader | compute (unary_bcast) | per window | Not shared with cb_coefs: both are live when the reader runs ahead (GRID pushes its weight / bias tables during the moments). |
| cb_partials | `2 W` float32 tiles (ROWS / COLS) | S1, S2 of one window | `{windows: streams}` | float32 | compute | reader | moments -> the reader's sums | Not shared: the only compute -> reader channel. |
| cb_coefs | ROWS / COLS: `3 W` float32 tiles (mean, a, b per window); GRID: `2 W` (w, b per tile column) | one window's tables | `{windows / tile columns: streams}` | float32 (`UnpackToDestFp32`) | reader | compute (unary_bcast) | per window / tile | See cb_pivots. |
| cb_gstats | `2 G` float32 tiles (GRID) | (mean, rstd) of every group of the unit (per-sample values in column 0) | `{groups: spans -> G}` | float32 (`UnpackToDestFp32`) | compute | compute (unary_bcast) | moments -> end of the unit's normalize | Not shared: every group's pair is read by the normalize of every tile it crosses. Bounds GRID to ~100 groups at the 1 MB budget (ValueError beyond). |
| cb_gstats_out | `2 W` float32 tiles (GRID, statistics) | one group's pair | `{groups: streams}` | float32 | compute | writer | per group | Not shared with cb_gstats: a CB with two consumers would be a race; compute packs the pair twice. |
| cb_stage | 1 page of `128 Wr + 16 Gu + 16 Gu` B (+ `64 Gu` streamed), never pushed | weight / bias face rows; float64 sums and 16-byte records per group; streamed: one 64-byte pivot read per group | `{channels: Wr row pairs; groups: Gu}` | bytes | reader (NoC reads, solve) | reader | kernel (face rows) / unit (sums, records) | Reader scratch; the records are the NoC payload to core 0. |
| cb_stats_inbox | 1 page of `16 NG` B (ROWS / COLS, statistics) | one record per (sample, group) | `{groups: spans -> NG}` | float32 bits | the units' readers (NoC) | core 0's writer | unit solves -> end | Written remotely: allocated on every core for address identity. |
| cb_stats_tiles | ROWS / COLS: `2 St` tiles; GRID: `2 Gt` (statistics), never pushed | the mean and rstd tile images | `{groups: St / Gt tiles}` | x dtype | writer | writer (NoC writes) | end of kernel (core 0) / per unit (GRID) | Writer scratch. |

Footprint (bfloat16, weight + bias + statistics; `_plan`): (2, 64, 1000) G 8 ROWS 148.9 KB (U = 32); (40, 64) G 16
GRID 209.0 KB (cb_gstats 32 pages); (2, 48, 9, 9) G 4 COLS 96.6 KB; streamed (1, 32, 40000) G 4 ROWS 212.7 KB
(U = 1250 through a 64-tile ring) and channels_last (1, 320, 60, 60) G 32 COLS 218.0 KB (U = 1130). Budget
`L1_BUDGET_BYTES` = 1048576, re-chosen against the free L1 under pressure (the engine's rule).

### Data-movement budget, lanes

| Tensor | DRAM crossings | Why that many | Cross-core traffic |
|--------|----------------|---------------|--------------------|
| x | resident: 1; streamed: 2 | a unit's statistics need all of its tiles before any is normalized; the streamed unit does not fit L1 | none |
| x, pivot elements | resident: 0 (read from the resident tiles); streamed: + 64 B per group of the unit | the group's first element | none |
| weight, bias | 64 B per 16 channels, per tensor, per core | row 0 of the (C,) TILE tiles, read once per core | none |
| out | 1 | written as normalized | none |
| mean, rstd | 1 (ROWS / COLS: core 0, whole tiles; GRID: each unit its tile row) | (N, G) tiles | ROWS / COLS: per unit one record write of `16 Gu` B to core 0 + one semaphore increment |

## aten_group_norm Refinement 5: float32, as built

No CB added, resized, merged or removed on any program. A float32 x doubles the page of every x-dtype CB (cb_x,
cb_x_ring, cb_out, cb_stats_tiles: 4096 B a tile); the plans already size them from x's dtype, so the residency
thresholds halve in tiles: NCHW (2, 320, 128, 128) stays resident at 94 tiles per core (~0.45 MB), (1, 512, 256, 256)
streams with a resident prefix in float32 (298 tiles per core do not fit the 1 MB budget; bfloat16 is resident), the
engine's two pass starts at half the bfloat16 size ((1, 128, 512, 512) channels_last). The only descriptor change is
the unpack mode of x's CBs on the NCHW (`cb_x`, `cb_x_ring`) and lanes (`cb_x`) programs: `UnpackToDestFp32` for a
float32 x (`FP32_X_TO_DEST`), legal because their every consumer is a CopyTile into the SFPU passes (no FPU reads
them). Data-movement budget unchanged in crossings (bytes double with the element).

## aten_group_norm Refinement 6: SDXL speed (NCHW), as built

No CB added, resized, merged or removed; every row of the Refinement 3 table stands. What changed is the budget the
plan is solved against and two contents:

- Budget: `L1_BUDGET_BYTES = None` = the L1 free at call time (below the lowest L1 allocation) less
  `L1_FREE_MARGIN_BYTES`, quantised to `L1_BUDGET_QUANTUM`: 1441792 B (1.375 MiB) on an empty Blackhole core
  (1460864 B per bank), against the engine's 1048576. An int caps it (the forced-stream unit tests). Under L1
  pressure (an L1 x or output) the free L1 shrinks and the plan follows, as before.
- Effect on the SDXL cells (bfloat16, weight + bias + statistics): (1, 256, 512, 512) resident at 596 tiles per core
  (1275136 B; was streamed with `p = 421`); (1, 128, 1024, 1024) streamed with `p = 613` (was 421; 1441024 B). The resident cells
  were already resident (largest (1, 512, 256, 256), 298 tiles, 664.9 KB). float32 (1, 512, 256, 256) (298 tiles of
  4 KB, 1312064 B) now resident too; float32 (1, 256, 512, 512) streams with `p = 265` (was 169).
- cb_coefs: the `[w, b]` half of each entry is written right after the loads, the `[p, e, rstd]` half after the
  combine (one reservation, one push after both).
- cb_segs: the solve is float32 (the entries were float32 already).

### Data-movement budget, NCHW (Refinement 6)

| Tensor | DRAM crossings | Change |
|--------|----------------|--------|
| x | resident: 1; streamed: 1 + (n - p) / n | (1, 256, 512, 512): 1.30 -> 1 (resident); (1, 128, 1024, 1024): 1.65 -> 1.49 (`p` 421 -> 613 of 1192) |
| out, weight, bias, mean, rstd | as Refinement 3 | none |

Cross-core traffic unchanged. NoC assignment (not a byte count): odd grid columns read on NoC1 and write on NoC0
(`DM_NOC_SPLIT = "cols"`).
