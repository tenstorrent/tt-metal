# L1 Ledger: aten_cat

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes from `op_design.md` → Blocking
Model: `out_page` (the folded `group × cat × inner` output page order; extent `block_tiles`), its folded
components `group`, `cat`, `inner`, and the in-tile element axes `elem_row × elem_col` (fixed 32 × 32, the page).

No compute kernel exists, so no CB passes through DEST: every page format is the tensor dtype, a dataflow-only
payload (audit 2's mechanism reason), and `fp32_dest_acc_en` does not apply.

## Inventory decisions (before any sizing)

| Phase boundary | Decision | Buffer saved |
|----------------|----------|--------------|
| DRAM read → output tile (`tile_runs`) | **pack into the destination**: each input tile is read straight into the `cb_output_tiles` slot it becomes; there is no input CB | one input CB |
| copy → padding mask | **transform in place** on the reserved slot, with real credit: the reader masks *before* its `cb_push_back`, so the writer's `cb_wait_front` orders after the mask (no credit-less in-place phase) | one masked-tile CB |
| base source → assembled tile (`assemble`) | the base contribution (shift 0) is read straight into the output slot | one staging slot per assembled tile |
| DRAM-congruent shifted source → assembled tile (`assemble` h, Refinement 3) | **pack into the destination**: a contribution whose row shift keeps source and slot congruent mod 64 B (every shift for 4-byte dtypes, even shifts for bf16) is read from DRAM straight into its rows of the slot (only its valid face rows / faces) | the staging slot and the L1→L1 copy of every such contribution (the decode KV append's new token, paged KV's odd blocks) |
| non-base source → assembled tile (`assemble`) | needs staging: a DRAM read cannot land at a non-congruent offset (DRAM 64 B / L1 16 B congruence), so those rows / columns are copied L1→L1 from a staged tile (along h only the contributing rows are read into it) | — (`cb_staging_tiles` is the one buffer this regime adds) |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_output_tiles` | `CB_DEPTH_BLOCKS × BLOCK_TILES` (= 2 × 8 = 16) | `2 × block_tiles` at peak: block i+1 being filled by the reader while block i is drained by the writer | `{out_page: spans → BLOCK_TILES × CB_DEPTH_BLOCKS, group: streams, cat: streams, inner: streams, elem_row × elem_col: spans → whole tile (page)}` | output dtype: `Float16_b` (bf16) / `Float32` / `Int32` — bytes moved unchanged, never in DEST | reader (CB pointers: reserve / push). `assemble` h since Refinement 3: the writer also writes bytes into the front block's slots before its wait — the padding zeros and, when every core holds one block, the odd-numbered direct contributions — disjoint from every byte the reader writes; the CB's pointers stay single-producer | writer | whole kernel | none — the only CB of `tile_runs`; capacity = live set (the second block is the double buffer that overlaps reads with writes, `CB_DEPTH_BLOCKS`); cannot alias `cb_staging_tiles` (concurrent: staged rows are copied *into* reserved output slots). On a core whose assignment is < `2 × block_tiles` (every core of a ≤ 880-tile cat on 110 cores) part of the capacity is never touched — by design: the CB size is a pure function of dtype and the knobs, never of `core_tiles`, so one program serves every size along dim (program-cache contract: a decode step must not rebuild) |
| `cb_staging_tiles` (`assemble` only — allocated by the `assemble` program since Refinement 1 (h); Refinement 2 (w) reuses it unchanged: one staged source tile per non-base contribution segment, column segments copied out of it) | `STAGING_SOURCES_PER_TILE × BLOCK_TILES` (= 2 × 8 = 16) | the non-base source tiles of one block: ≤ 2 per output tile for a two-input seam (decode KV append: 1 per assembled tile); more inputs per tile flush the region mid-block, so the live set never exceeds capacity | `{out_page: spans → STAGING_SOURCES_PER_TILE × BLOCK_TILES source tiles of one block, group: streams, cat: streams, inner: streams, elem_row × elem_col: spans → whole tile (page)}` | input dtype (= output dtype) | reader (DRAM reads) | reader (L1→L1 face-row self-reads; private scratch addressed from the CB base, no reserve / push handshake) | from `gather_sources_block` to the end of `shift_block` of the same block (a mid-block flush — read barrier, copies, copy barrier — ends one batch early when a block stages more than capacity, e.g. many one-row inputs) | cannot share with `cb_output_tiles`: concurrent lifetime (copy source and copy destination are live together; the other half of `cb_output_tiles` holds the block the writer is draining). Not avoidable by reading into the slot: shifted rows / columns cannot be placed by a DRAM read (alignment) |

## Symbol table

| Symbol | Meaning | Bound | Predicate establishing the bound |
|--------|---------|-------|----------------------------------|
| `BLOCK_TILES` | `out_page` block extent | 8 | host constant (single source, CT arg) |
| `CB_DEPTH_BLOCKS` | depth of `cb_output_tiles` in blocks | 2 | host constant |
| `STAGING_SOURCES_PER_TILE` | non-base source tiles staged per output tile | 2 | host constant (a two-input seam needs ≤ 2) |
| `tile_bytes` | CB page size | 2048 (bf16), 4096 (float32, int32) | `dtype ∈ SUPPORTED ⊆ {bf16, f32, i32}` (validate) |
| `N` | kept inputs | ≤ 64 | `n_inputs != "over_64"` (validate) — appears only in common runtime args, in **no** capacity expression |
| `core_tiles` | this core's assignment | unbounded by design | streamed in `BLOCK_TILES` blocks — appears in **no** capacity expression |
| sizes along / across `dim` | op dimensions | unbounded | appear in **no** capacity expression (runtime args only) |

## Total per-core footprint

| Regime | Expression | bf16 | float32 / int32 |
|--------|------------|------|-----------------|
| `tile_runs` | `CB_DEPTH_BLOCKS · BLOCK_TILES · tile_bytes` | 32 KiB | 64 KiB |
| `assemble` | `(CB_DEPTH_BLOCKS + STAGING_SOURCES_PER_TILE) · BLOCK_TILES · tile_bytes` | 64 KiB | 128 KiB |

Every term scales with `BLOCK_TILES` (and `tile_bytes` through the dtype); `CB_DEPTH_BLOCKS` scales only
`cb_output_tiles`, `STAGING_SOURCES_PER_TILE` only `cb_staging_tiles`. Nothing scales with an op dimension, so no
budget predicate, safety fraction or blocking search exists. Headroom against the ~1.4 MB usable L1 is > 10× at
the largest dtype, so the perf lamps may raise `BLOCK_TILES` (e.g. to 16 or 32) without a fit check.

## Data-movement budget

Boundary: DRAM (the most expensive tier). Minimum: every kept input tile read once, every output tile written once.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| each kept input (`tile_runs`) | 1 | every input tile is exactly one output tile, read straight into its output slot | 0 |
| an input passed `m` times | `m` (one per occurrence) | contract: each occurrence is read (`read_once_repeated_input` rejected) | 0 |
| each kept input (`assemble` h, since Refinement 3) | ≤ 1 per byte: each output tile reads only its contributions' valid face rows (and faces 1 / 3 only when they hold valid columns), straight into the slot or, when not DRAM-congruent, into staging — a source tile that straddles two output tiles is read as two disjoint row ranges | masked-tile + direct sub-tile reads | 0 |
| each kept input (`assemble` w) | 1 for tiles that feed one output tile; ≤ 2 for a shifted input's tiles that straddle two output tiles | the output-page walk keeps no source tile resident across output tiles (`assemble_sliding` deferred) | 0 |
| empty inputs | 0 | dropped on host | 0 |
| output | 1 | each output page written once, whole tile, by its owning core (padding zeroed in L1 first) | 0 |

Bytes per tier on the perf shapes (bf16; local L1 traffic only on masked / assembled tiles):

| Shape | Regime | DRAM read | DRAM written | Cross-core | Local L1 copies / zeros |
|-------|--------|-----------|--------------|------------|-------------------------|
| rotate_half prefill, 2 × (1, 16, 128, 64), dim −1 | `tile_runs` (w) | 512 KiB | 512 KiB | 0 | 0 |
| KV append chunk, (1, 8, 1024, 128) + (1, 8, 128, 128), dim −2 | `tile_runs` (h) | 2.25 MiB | 2.25 MiB | 0 | 0 |
| decode KV append, (1, 8, 46, 128) + (1, 8, 1, 128), dim −2 | `assemble` (h) | 94 KiB (Refinement 3: 32 whole tiles + 32 × 15 valid rows; was 192 KiB of whole tiles) | 128 KiB | 0 | 32 assembled tiles × 17 rows zeroed (by the writer); 0 copies (the new token's row is read straight into the slot) |
| HF first KV update copy, (1, 8, 128, 128) | `tile_runs` (N = 1) | 256 KiB | 256 KiB | 0 | 0 |
| Phi-2 rotate_half, 2 × (1, 32, 128, 16), dim −1 | `assemble` (w) | 512 KiB (each source tile once) | 256 KiB | 0 | 128 assembled tiles × 2 whole-face NoC copies (1 KiB) |
| GPT-J rotary stack, 2 × (1, 16, 16, 32, 1), dim −1 | `assemble` (w) | 1 MiB (each source tile once) | 512 KiB | 0 | 256 tiles × 32 one-element RISC copies + column zeros of 32 rows |

> Cheapest-traffic split considered: contiguous ranges of the folded output-page axis — every input tile read
> once, every output tile written once, no cross-core traffic (the minimum, 0 B above it on every tier).
> Implemented: the same split (`tile_runs`), so the implemented split is the cheapest. For `assemble` (R3) the
> cheapest is `assemble_sliding` — delta: ≤ 1 re-read source tile per (group, inner) per shifted input that
> straddles output tiles; 0 B on every perf shape, 5 tiles (10 KiB) over the gated regression items `w_seam`,
> `rank1`, `w_three_partial`. Implemented (R3): the output-page walk. Deferred because no perf or gated golden
> shape has a shifted input spanning more than one output tile per (group, inner) beyond those 5 tiles, and the
> output-page walk keeps the shared writer, the split and `cb_output_tiles` unchanged, so the sliding walk stays
> reachable as a reader-and-writer page-order change.

> Refinement 4 (`tile_runs`, perf lamp "Core placement"): with a DRAM output whose input pages sit in their output
> pages' banks (run lengths multiples of the bank count, or one group with bank-multiple prefixes — copies, h cats of
> 8-tile-multiple runs, most outer stacks), the output pages are split by DRAM column instead of in contiguous ranges:
> each core takes its own column's pages (`aten_cat_common.hpp` `COMMON_ARG_CLASS`). DRAM crossings are unchanged (every
> input tile read once, every output tile written once, 0 cross-core); only which core moves which page changes, so its
> NoC1 writes and its reads stay in the bank column just west of it (kv_append_chunk −6.7 %, unet_skip −5.8 %,
> kv_first_update −7.6 % device time). No CB changes: `cb_output_tiles` keeps its capacity; the parked trid pipeline
> (`HANDSHAKE_TILES` / `READ_AHEAD`) reserves ahead inside that same capacity.

> Perf 2 (`assemble` h, idea `decode_critical_issue`): on a core that holds ONE block (CT `writer_shares`, chosen on
> host when every core's assignment is <= `BLOCK_TILES`), the second block of `cb_output_tiles` — never reserved on such
> a core, so never touched by the CB's pointers — is the writer's private staging scratch: the odd-numbered
> non-DRAM-congruent contributions of <= `WRITER_STAGED_ROWS` rows (the odd decode step's new row) are read there over
> NoC1 and RISC-copied into the reserved front block's slot before the writer waits. No CB grows and no new CB is
> allocated (peak L1 unchanged); it needs `CB_DEPTH_BLOCKS >= 2` (asserted on host). Perf 2 (`assemble` w) changes no
> CB: the tile pipeline and the column engine use the existing staging region and scratch zero tile.
