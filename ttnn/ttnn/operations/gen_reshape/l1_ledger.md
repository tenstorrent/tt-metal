# L1 Ledger: gen_reshape

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Symbols: `op_design.md` → Notation.
Block axes (from the Blocking Model): `out_atom` (folded `out_tile_col` × `out_row`, extent `block_atoms`,
i.e. `T = block_atoms·atom_rows` TRS), `half` (2), `face_row_elem` (16 elements = `F` bytes), `movers` (2 per core).

Inventory, before any sizing: three buffers per mover, each forced by a mechanism, none removable without
changing what the op can express.

- `cb_src_stage`: DRAM reads must land at an address ≡ source (mod 64), so a face-row cannot be read
  straight into its output position (odd/even row parity differs); something must hold source geometry.
- `cb_dst_image`: output runs are contiguous in output byte order, which the staging order is not; the
  element-run regime cannot write sub-face-row pieces to DRAM at all (16-B write congruence). Dropping it
  for `tile_face_row` only is the "store realization" perf lamp, not a default.
- `cb_move_plan`: copies must wait for the read barrier, the walk that discovers them runs before it;
  recording the walk (8 B per face-row) is cheaper than re-walking it.

No budget predicate is introduced beyond the BB-05 cap on `block_atoms`; every golden INPUTS shape is one
block per mover at a few KB per core.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_src_stage_m0` | 1 page of `stage_depth · align_up(2T·S·(F + A), 64)` B | the block's distinct source face-rows (`≤ 2T·S`, exactly `2T` in `tile_face_row`) + per-run phase pad `< A` | `{out_atom: spans → T, half: spans → 2, face_row_elem: spans → F, movers: one per mover}`; input preimage enters through `S` | input dtype (dataflow-only payload; never through DEST; no `fp32_dest_acc_en` exists) | mover 0 (NoC reads) | mover 0 (CPU loads) | `gather_block` → end of `permute_block`, every block | cannot share with `cb_dst_image_m0`: both live during `permute_block` (read one, write the other); cannot share with `cb_move_plan_m0`: plan is written during the same walk that issues reads into staging. Capacity > live set by the phase pad (DRAM read congruence) and by the `S` bound (element-run worst case) |
| `cb_dst_image_m0` | 1 page of `image_depth · align_up(2T·F, 64)` B | the block's output face-rows, exactly `2T·F` (less where `trs_halves = 1`) | `{out_atom: spans → T, half: spans → 2, face_row_elem: spans → F, movers: one per mover}` | input dtype (dataflow-only) | mover 0 (CPU stores) | mover 0 (NoC writes) | `permute_block` → `writes_flushed` at the next block's `permute_block` | cannot alias staging (concurrent in `permute_block`); cannot alias the plan (tile table read by `store_block` while the image is being written out); capacity = live set |
| `cb_move_plan_m0` | 1 page of `align_up(16·S·T + 16·block_atoms, 64)` B | copy entries (`2T` in `tile_face_row`, `≤ 2T·S` element-run) × 8 B + tile entries (`≤ block_atoms`: an atom never straddles an output tile, so each tile entry holds ≥ 1 whole atom of the block) × 16 B | `{out_atom: spans → T, half: spans → 2 (one entry per face-row), face_row_elem: streams (one entry per piece, not per element), movers: one per mover}` | UInt32 (raw words) | mover 0 | mover 0 | `gather_block` → `store_block`, every block | cannot share with staging (written while reads land) or image (tile table consumed while the image is written out); capacity > live set only by the `S` bound in element-run (S = 1 in `tile_face_row`, so equal) and by ragged atoms |
| `cb_src_stage_m1` | as m0 | as m0 | as m0 | as m0 | mover 1 | mover 1 | as m0 | cannot share with any m0 buffer: the two movers run concurrently on disjoint atom ranges |
| `cb_dst_image_m1` | as m0 | as m0 | as m0 | as m0 | mover 1 | mover 1 | as m0 | as above (concurrent with mover 0) |
| `cb_move_plan_m1` | as m0 | as m0 | as m0 | as m0 | mover 1 | mover 1 | as m0 | as above (concurrent with mover 0) |

### Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `e` | 2 (bf16) or 4 (fp32), Phase 0; 4 (int32 / uint32, Refinement 1) | SUPPORTED dtype |
| `F = 16·e` | 32 or 64 B | `e` |
| `A` | 64 B on Blackhole (32 on Wormhole) | `ttnn.get_dram_alignment()` (HAL) |
| `atom_rows = max(1, A/F)` | 1..2 | `A`, `F` |
| `S` | 1 if `W_in % 16 == 0 and W_out % 16 == 0`; 3 if `W_in ≥ 16`; `ceil(15/W_in) + 1 ≤ 16` otherwise | regime predicate + `W_in` |
| `block_atoms` | `min(max atoms over movers, floor(1347776 / (movers_per_core · bytes_per_atom)), MAX_BLOCK_ATOMS)`, then lowered one atom at a time until the `align_up`-rounded total fits | BB-05 cap (host); `MAX_BLOCK_ATOMS` knob (default none = coarsest fit) |
| `T = block_atoms · atom_rows` | as above × `atom_rows` | `block_atoms` |
| `stage_depth`, `image_depth` | 1 (Phase 0) | host knobs `STAGE_DEPTH`, `IMAGE_DEPTH` |
| `movers_per_core` | 2 (Phase 0) | host knob `MOVERS_PER_CORE` (1..2) |

### Footprint

`bytes_per_atom = atom_rows·(stage_depth·2·S·(F + A) + image_depth·2·F + 16·S) + 16` (per mover)

`L1 per core = movers_per_core · (stage_depth · align_up(2T·S·(F+A), 64) + image_depth · align_up(2T·F, 64) + align_up(16·S·T + 16·block_atoms, 64))` ≈ `movers_per_core · block_atoms · bytes_per_atom`

One host helper (`_slot_bytes`) produces the three per-mover terms; the BB-05 cap, the CB sizes and
`describe_plan()["l1_bytes_per_core"]` all derive from it.

| Term | Scales with |
|------|-------------|
| staging `2T·S·(F+A)` | `block_atoms`, `S` (regime / `W_in`), `stage_depth` |
| image `2T·F` | `block_atoms`, dtype, `image_depth` |
| plan `16·S·T + 16·block_atoms` | `block_atoms`, `S` |
| `× movers_per_core` | mover knob |

Worked values: `tile_face_row` bf16 on Blackhole (`S=1, F=32, A=64, atom_rows=2`): `bytes_per_atom = 2·(192 + 64 + 16) + 16 = 560` per mover → 1120 B per atom per core; the cap allows `block_atoms ≤ 1203`. Element-run fp32 with `W_in < 16` (`S=16, F=64, atom_rows=1`): `bytes_per_atom = 4096 + 128 + 256 + 16 = 4496` → cap `block_atoms ≤ 149`. Production bf16 maximum: the largest `G` is 2304 atoms (`(1,1,16,4608)→(16,1,4608)`), ≤ 11 atoms per mover at `P = 110` → 12416 B per core, two orders of magnitude under 1347776.
Host plan values (110-core Blackhole grid; checked against the golden run's graph-capture L1 peak, see `verification_report.md`): `(1,1,16,4608)→(16,1,4608)` 12416 B (`block_atoms = 11, T = 22`), `(16,1,5120)→(1,1,16,5120)` 6784 B (`block_atoms = 6, T = 12`), `(1,16,6,256)→(1,1,16,1536)` 2304 B, `(16,1,64)→(1,1,16,64)` 1152 B.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | 1 (`tile_face_row`); ≤ 2 for face-rows straddling two output face-rows in different half-passes or blocks (`tile_element_run`) | output-stationary gather: each logical input face-row is the preimage of exactly one output face-row when both W are multiples of 16; consecutive reuse (`last fetched face-row`) removes repeats inside one half-pass; tile padding rows are never addressed | 0 |
| output | 1 | each output atom is owned by exactly one mover and written once from its image; padding rows never written | 0 |

Totals per tier (`tile_face_row`): DRAM read `N·e`, DRAM write `N·e`, cross-core NoC 0, core-local L1:
`N·e` landed by the NoC, `N·e` CPU-copied staging → image, `N·e` sent by the NoC. `tile_element_run`
adds at most the padding columns of each row's last face-row on both sides plus ≤ 1× of the straddling
input face-rows. Transaction count, not bytes, is the binding cost at production sizes: one read per
coalesced input face-column run, one write per merged output face run.

> Cheapest-traffic split considered: output atoms, column-major fold (tile column outer, logical row
> inner) — 0 B delta on every tier versus any other non-rejected split, and the fewest transactions.
> Implemented: the same split. It is the cheapest; no split is deferred for traffic reasons.

## rm_row_gather (Refinement 1: ROW_MAJOR, any of bf16 / fp32 / int32 / uint32)

Same three buffers per mover, same CB slots (0..5), same forcing mechanisms; only the geometry changes.
Atom = one `A`-byte chunk of an output page slot (`align(W_out·e, A)` bytes); `EA = A/e` elements.
`S_rm = min(EA, ceil((EA − 1)/W_in) + 1)` input pieces per atom (1 for `[1,W]→[W,1]`, 16 for int32 `W_in = 1`).
`G = RM_READ_GAP_BYTES` (default `A`, bounded to `[0, A]`). One host helper (`_rm_slot_bytes`) feeds the BB-05
cap (via the shared `_fit_block_atoms`), the CB sizes and `describe_plan()["l1_bytes_per_core"]`.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_src_stage_m{0,1}` | 1 page of `stage_depth · align_up(block_atoms·S_rm·(2A + max(A, G)) + A, 64)` B | the block's A-aligned covering read runs: a new run stages `< 3A` per piece, an extension `≤ G + 2A`; `+A` slack so the kernel can start the slot DRAM-aligned | `{out_atom: spans → block_atoms, elem: streams (one piece = one input-row run), movers: one per mover}` | input dtype (dataflow-only) | mover m (NoC reads) | mover m (CPU loads) | gather → end of permute, every block | cannot alias image (both live in permute) or plan (written while reads land); capacity > live set by the A-rounding of runs and the gap read-through |
| `cb_dst_image_m{0,1}` | 1 page of `image_depth · align_up(block_atoms·A + A, 64)` B | exactly `block_atoms` A-byte slot chunks (valid bytes + the slot's alignment padding, written as-is) + `A` alignment slack. Linear fold (default, Refinement 2): laid out BANK-GROUPED — pages `p0+g, p0+g+NB, …` consecutively per group `g` — so each group is consecutive bytes of one bank; bank fold: DRAM byte order | `{out_atom: spans → block_atoms, movers: one per mover}` | input dtype | mover m (CPU stores) | mover m (NoC writes, one per (block, bank)) | permute → writes_flushed at the next block's permute | cannot alias staging (concurrent in permute); capacity = live set + slack |
| `cb_move_plan_m{0,1}` | 1 page of `align_up(8·S_rm·block_atoms, 64)` B | one copy entry per piece; no tile table (the store derives its ≤ NB group writes from the block's first page/chunk under the linear fold, or re-walks the bank-affine cursor) | `{out_atom: spans → block_atoms, elem: one entry per piece}` | UInt32 | mover m | mover m | gather → permute | cannot share with staging (written while reads land) |

**Refinement 3 (default `RM_FOLD="linear"`):**
- `cb_move_plan_m{0,1}`: **deleted** under the linear fold. Its forcing mechanism ("the walk that discovers the copies runs before the read barrier") is gone: the staged range is the input stream at a uniform row pitch, so every copy source is closed-form (`stage_base − lo0 + (r − r0)·pitch + c·e`) and the copies run straight off the fold cursor after the barrier. `_rm_slot_bytes` returns plan = 0 and the descriptor skips the CB. The bank fold keeps it.
- Shared read (`RM_SHARED_READ`, default on when every mover has one block, two movers per core, depth 1): `cb_src_stage_m0` pools both movers' staging slots (`movers_per_core × stage slot`, same total as before) and holds the core's whole stream range, read by ONE mover per core; `cb_src_stage_m1` is not allocated. Producer: the core's reader mover (NoC reads); consumers: both movers (CPU loads), ordered by a local semaphore (`SHARED_READ_SEM`, reader sets after its read barrier, the waiter resets after seeing it). This is a raw-L1 scratch shared under semaphore handoff, not a push/pop CB stream, so the single-producer/single-consumer CB rule is not exercised (no CB pointer ops on it).
- Bank split (`RM_BANK_SPLIT`, whole-page atoms): unchanged image sizing — mover m takes bank groups `m, m+2, …` of the core range, which is exactly its linear share (`ceil`/`floor` of the core count, NB even; kernel ASSERT).
- `l1_bytes_per_core` drops by the plan term: `[1,4096]→[4096,1]` int32 17920 → 17280 B (host plan).

Worked values (Blackhole, `A = 64`, 110 cores, `G = A`): `[1,4096]→[4096,1]` int32: 4096 atoms, ≤ 19 per mover,
`S_rm = 1` → 17920 B per core. `[1,3844]→[3844,1]`: 17024 B. `[8,1]→[8]` int32 (`S_rm = 16`, one atom): 6784 B.
`[4096,1]→[1,4096]` int32: 13312 B. All ≥ 75× under 1347776.

Data-movement budget (rm_row_gather): input — linear fold (default, Refinement 2): a block is one
contiguous stream range, so each needed input byte crosses DRAM exactly once, plus `< 2A` of rounding per
input row the block crosses (one covering read per row, issued before the walk). For `[1,4096]→[4096,1]`
int32 that is ~19·4 B + ≤ 128 B per mover, ≈ 28 KB total from the single input bank. Bank fold
(`RM_FOLD="bank"`): reads through the NB-page stride, `≈ NB·e·atoms` bytes per mover (~133 KB total on the
flagged shape, all from one hot bank — the await bottleneck Refinement 2 removed). The gap `G` applies only
to the bank fold. Output — every output slot byte (valid + alignment padding) crosses DRAM exactly once,
one write per (block, bank): ≤ NB writes per block under the linear fold. Cross-core traffic 0.
Refinement 3 (shared read): one covering read per CORE (not per mover) of the core's contiguous stream range —
the same input bytes cross DRAM once, plus `< 2A` rounding per input row per core instead of per mover
(flagged shape: 110 reads of 192–256 B instead of 220 of 128 B, split 55/55 over the two NoCs). Under the bank
split each mover writes ≤ NB/2 groups, so a core still issues ≤ NB writes per (core, bank). Output crossings
unchanged (1).

## Refinement 6: L1 / sharded placements, rm_page_runs, bfloat8_b tiles

No new CB slot; the existing per-mover slots (0..5) change size only.

- **Placement.** Views (no program) allocate nothing. L1 interleaved copies allocate the output in L1 (the input's
  placement), on the same cores as the CBs. The CBs are a few KB per core on every measured form, the same budget as
  before (BB-05 cap unchanged). The tile mover keeps `A = 64` (DRAM alignment, stricter than L1's 16) for its
  atoms and phase pads. The RM movers take `A` from the buffer type: 16 on L1, so L1 atoms are 16-byte chunks and the
  bank groups are `NUM_L1_BANKS`. Group write addresses are computed at the write instead of in an NB-entry stack
  array, so `group_dst` keeps 1 slot. Sharded inputs reach the movers only on views; sharded copies are refused
  (6b), so no shard-backed CB exists.
- **rm_page_runs** (both row sizes multiples of `A`). One buffer per mover: `cb_src_stage_m{0,1}`,
  `stage_depth · align_up(block_pages · W_out·e + A, 64)` B. Live set: the block's stream range (whole output pages),
  `+A` slack to start it aligned. Producer: mover m's NoC reads. Consumer: mover m's NoC writes, straight from
  staging. Lifetime: issue → `writes_flushed` before the slot is reused. `cb_dst_image` and `cb_move_plan` are **not
  allocated** (size 0): no CPU copy happens, because every output page is a contiguous, aligned run of the staged
  stream. Shares with: nothing else exists. `block_pages` fits the same BB-05 cap through `_fit_block_atoms`.
  Data movement: each input byte crosses once (one read per input row of the block), each output page once (one
  write per page). Cross-core traffic: 0.
- **bfloat8_b tiles** (`tile_face_row` only, `e = 1`, `F = 16`, `atom_rows = 16` = one face band of a tile, tile
  1088 B = 64 B of exponents + 1024 B of mantissas). Same three buffers per mover, each extended by one region after
  the existing one:
  - staging: `+ 2T·(16 + A)` B for the sources' 16-byte face exponent rows (a second read-run stager; offset
    `kExpStageOff`);
  - image: `+ 64·block_atoms` B, one exponent section per output tile entry (offset `kExpImageOff`);
  - plan: `+ 8·2T` B of exponent-copy entries `{src, dst}` and `+ 32` B of store list per tile (≤ two 16-byte
    exponent-row writes).
  - Shares with / why not: the exponent regions are live exactly when their mantissa twins are (same gather → permute
    → store window), so they extend those buffers instead of aliasing them.
  - Data movement: input mantissas cross once, input exponent rows once per (block, source face column) run. Output
    mantissas cross once, output exponent rows once per (atom, face).
  - Host helpers: `_slot_bytes(..., bfp8=True)` and `_bfp8_regions` (single source for the kernel offsets).

## Refinement 6b — read lanes on sharded tile copies

Tile image path only, and only when the input is L1 sharded (`TILE_READ_LANES["sharded"] = 2`; interleaved and
bfloat8_b keep 1, so their CBs are unchanged). No CB added; two existing buffers grow per mover:

- `cb_src_stage_m{0,1}`: `+ 2T·S·G` B (`G = TILE_READ_GAP_BYTES`, default one face-row `F`). A lane's run may read
  through a gap of up to `G` bytes of its page, so each copy stages at most `F + G + A` (was `F + A`). Live set and
  lifetime unchanged (gather → end of permute); a lane's run is staged and issued when the lane is evicted.
- `cb_move_plan_m{0,1}`: `+ 4·2T·S` B, the block's run table (one 4-byte staging address per run, `≤` one run per
  copy), after the store list. Written as runs are issued during the walk, read by the copy-entry patch pass after
  it; same lifetime as the plan (gather → store). Shares with / why not: lives inside the plan page it extends — the
  copy entries it resolves are in the same page, so it cannot move to staging (written while reads land) or the
  image (written by the permute that consumes the patched entries).
- Data movement: output shard placement does not change DRAM/L1 crossings — each input byte is still read once per
  output face-row that needs it, plus at most `G` read-through bytes per copy (≤ 2x on stride-2 sources); each
  output byte is written once. Read REQUESTS drop: `(1,1,768,64)->(1,1,1536,32)` HS on 3 cores goes from one 32 B
  read per output face-row to one read per (page, face-row range) per block.

## Refinement 13 — bfloat4_b tiles; read lanes on block-float face-row copies

No CB added, no CB resized by a new formula: bfloat4_b runs the bfloat8_b buffers (`_slot_bytes(..., bfp8=True)`) with
`F = 8` (16 four-bit elements per face-row; tile 576 B = 64 B of exponents + 512 B of mantissas).

- `cb_src_stage_m{0,1}`: `2T·S·(8 + A)` B of mantissa face-rows + the same `2T·S·(16 + A)` B exponent-row region as
  bfloat8_b. Element-run copy entries address nibbles (`{src nibble addr, (image nibble offset << 8) | nibbles}`), so
  the plan entries are unchanged in size.
- `cb_image_m{0,1}`: `2T·F` B (as before, `T = 16·block_atoms`): each face-column half of an atom takes a whole face
  (16 rows) of image room even when the face band holds fewer valid rows, so every image region a write sources keeps
  its destination's 16-byte NoC phase (8-byte face-rows would otherwise start regions at 8 mod 16). The formula
  already reserved it; the kernel now uses it for bfloat4_b (`img_rows`).
- Read lanes on block-float face-row copies (bfloat8_b and bfloat4_b, sharded inputs; element-run copies keep 1
  lane): `cb_src_stage_m{0,1}` mantissa region `+ 2T·S·G` (the exponent region's offset `kExpStageOff` moves behind
  it), `cb_move_plan_m{0,1}` `+ 4·2T·S` run table, placed AFTER the exponent copies (it previously aliased their
  address, which only held while the two never coexisted). Shares with / why not: both live gather → permute with the
  exponent copies, so they cannot share.
- Data movement: as bfloat8_b — input mantissas and exponent rows cross once (plus at most `G` read-through bytes per
  lane run), output mantissas once, output exponent rows once per (atom, face). Native: 3-6 programs (typecast,
  reshape, fill pad, typecast), each crossing the tensor.

## Refinement 7 — pad_value fill, page copies, free-L1 budget

- `cb_move_plan_m{0,1}` (tile image path, only with `pad_value` on an output with tile padding):
  - `+ 64·block_atoms` B of store list (≤ 4 padding writes per tile, `PAD_STORE_EXTRA_BYTES`). The kernel's store
    region is `kSlEntries = 4 + 2·bf8 + 4·pad` entries per tile; the bf8 exponent copies and the read-lane run table
    move behind it, so the layout without pad fill is unchanged.
  - `+ 16·F` B: one face of the pad value at `kPadFaceOff` (= the CB_ALIGN-rounded plan bytes). It is written once at
    kernel start (one CPU face-row, doubled by 4 local NoC writes), read by the padding writes, and lives the whole
    kernel.
  - Shares with / why not: no other buffer is live for the whole kernel; the image is rewritten every block.
  - Data movement: output padding bytes are written once (native's FillPad pass is a second program).
- **Page copies** (relabel / shrink): the `rm_page_runs` buffers (`cb_src_stage_m{0,1}` only), with page = one input
  page. Each input page of the output's extent crosses once, each output page once.
- **Budget**: `_fit_block_atoms` fits to `_l1_budget()` = min(`L1_OP_BUDGET`, free L1 per bank - `L1_FREE_MARGIN`
  = 0) when the device holds less than the budget free. Free L1 = the lowest allocated L1 address relative to the
  allocator base (the CB region's room), measured after the output is allocated (Refinement 12; was the largest free
  block less 16 KiB). Smallest plan: one atom, single-buffered, on one mover (`_fit_movers`, used only where the
  two-mover one-atom plan does not fit): e.g. rm [64,97]->[97,64] bf16 576 B vs 1152 B on two movers.
