# L1 Ledger: groupnorm_sc_N_1_HW_C_b

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes, from `op_design.md` → Blocking Model:

| Axis | Meaning | Block extent |
|------|---------|--------------|
| `n` | image | 1 |
| `ht` | tile rows | `rows_core`, streamed in chunks of `h` rows; `K` chunks resident |
| `wt` | channel tiles | `W = Wt_core` |
| `g` | group lanes | `G_core ≤ 32`, one tile row |
| `i` | gather sender slots | `cpi`, `R = ceil(gr·cpi/32)` tile rows (`gr` = `plan.gather_rows`: 2 on an exact-moments plan, a Float32 input's default; else 1. R13 debug) |

`T = h·W`. `fp32_dest_acc_en = True`, `math_fidelity = HiFi3`. 2 KB = one bf16 tile page and 4 KB = one Float32 tile page.

**Formats (Refinement 4).** Page sizes come from one source, the descriptor's `Formats` record (`ttnn.tile_size` of
the tensors' dtypes). `in_tile` is the input tile page: 2 KB for bf16 input, 4 KB for Float32 input (DRAM interleaved
only). The output dtype is the input dtype. `amap_tile` is the γ/β map page: 2 KB for bf16 γ/β (or none), 4 KB for
Float32 γ/β. Below, "input format" means `in_dtype` with an `in_tile` page and "affine format" means `aff_dtype`
with an `amap_tile` page.
- **Input format:** the input-side CBs (0, 2, 3, 25) and the output-side CBs (1, 5, 26, 27).
- **Affine format:** the reader-built γ/β maps (13).
- **Unchanged:** the group map (12), pilot rows (22) and −1 tile (6) stay Float16_b. Their values are exact 0/1, a bf16
  sample, and −1; a Float32 pilot sample is truncated to its upper halfword, which is still a valid shift. The
  statistics and channel vectors stay Float32.
- **No `UnpackToDestFp32` on Float32 input.** Every consumer of the ring (2, 3) is an FPU op: pass-1 ELWADD/ELWMUL and
  pass-2 multiplies. The tilize input (0) feeds only the tilize, whose output (2) is FPU-consumed. So a lossless
  tilize would buy nothing. Float32 x reaches srcA as TF32 on both the TILE and RM paths, so the two paths are
  bit-identical (measured).

**bfloat8_b (Refinement 7).** TILE, DRAM interleaved only. `in_tile = 1 088 B`: a 64 B exponent section (one shared
exponent per 16-lane face row) followed by 1 024 mantissa bytes. The input-format CBs (2, 3, 5, 27) carry Bfp8_b pages:
the unpacker expands them to bf16 in srcA, and the packer forms each output face row's shared exponent. Three things
differ from bf16 / Float32:
- **Affine maps are bf16.** For bfloat8_b γ/β, `amap_dtype` is bf16, not γ/β's own format. A map tile holds one value
  per column, each in its group's row. A shared-exponent face row would make those values share an exponent and lose
  precision. The reader decodes γ/β's row 0 to bf16 instead. This is exact, because a bfloat8_b value has at most 7
  significant bits.
- **Staging is larger.** A TILE row-0 read stages 192 B per tile instead of 128 B: faces 0 / 1 plus the exponent
  section. This applies to the pilot (`Formats.pilot_tile_stage`) and to bfloat8_b γ/β (`Formats.aff_tile_stage`).
- **Statistics are unchanged.** Every statistic, partial and channel-vector CB stays Float32. No `UnpackToDestFp32`
  tag is added: the ring is FPU-consumed.

## CB ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_rm` (0) | `D_RM·T` (RM only; `D_RM = 2`) | `2T`: one chunk being tilized plus one landing | `{n: streams → 1, ht: spans → h (streams over B chunks), wt: spans → W, g: streams → none, i: streams → none}` | input format (Float16_b / Float32 input bytes; no DEST involved) | reader | compute | pass 1 + pass 2 (RM) | **Not shared.** It is live in both passes, concurrently with the input ring it feeds. Capacity exceeds one chunk because of double buffering (DRAM read ∥ tilize). |
| `cb_input_tiles` (2) | input ring, `K_alloc·T + STREAM·(TILE ? D_IN : 1)·T` (alias group A; `D_IN = 2`) | pass 1: up to `K·T` resident + `D_IN·T` streaming; pass 2: the `K·T` resident tail + the re-read chunk in flight | `{n: streams → 1, ht: spans → K·h resident + h streaming (streams over B chunks), wt: spans → W, g: streams → none, i: streams → none}` | input format (TILE: the input bytes; RM: the tilize copy — bf16 lossless, Float32 through srcA as TF32, the same values pass 1 / 2 read on the TILE path) | TILE: reader; RM: compute (tilize) | compute | pass 1 view: every chunk is popped here after its statistics; pass 2: re-read chunks are popped here after normalize | **Shares** the allocation with `cb_input_keep` (group A). Implementation deviation: the design's separate `cb_input_stream` (1) and `cb_input_resident` (2) are one FIFO ring. Both views are pushed in lockstep per chunk, so the ring's order is exactly the pass-2 order (resident tail, then re-read head) and one producer site / one consumer site per view replaces the stream/resident split (half the helper instantiations - required to fit the kernel-config ring under `--dev`). The byte total equals the design's `STREAM·(TILE·D_IN + RM·1)·T + K_alloc·T`. R3 (sharded RM, every core fully resident — the *ops path*, even shards included): the ring holds every piece's tile rows, `ring_pages = max over core rows (Σ piece rows)·W` (`K = B`, no stream slot). |
| `cb_input_keep` (3) | same allocation as (2) (alias group A) | `K·T` resident tail held from pass 1 into pass 2, plus the re-read chunk | same as (2) | input format | TILE: reader; RM: compute | compute | pass 1: the streamed head chunks `0..B−K−1` are skipped (popped unread); the tail `B−K..B−1` stays fronted → pass 2 normalize pops it, then each re-read | **Shares** with `cb_input_tiles` (group A): the second read cursor that keeps the tail resident without offsets. The reader (TILE) / tilize (RM) reserves both views before writing a chunk, so a resident chunk's bytes are never overwritten before pass 2 pops them. |
| ~~`cb_x_squared` (4)~~ | **deleted (Perf 1)** | — | — | — | — | — | — | Pass 1 accumulates `x − k` and `x·(x − k)` elementwise in fp32 DEST over the chunk's tile rows (`moments_rows`, raw LLK) and collapses each column once per window; there is no intermediate. Group B (x² / output) is gone with it. |
| `cb_output_tiles` (5) | DRAM: the **writer's share** of the pass-2 output, `out_writer_chunks·T` pages of `in_tile` (2 when L1 has a chunk to spare after the resident ring, else 1; Perf 2). Sharded TILE: **the output shard** (in place: the input shard). Sharded RM: not used (pass 2 pack-untilizes into `cb_output_rm`) | DRAM: 1–2 chunks (normalize ∥ the writer's DRAM write) | `{n: streams → 1, ht: spans → h (streams over B chunks), wt: spans → W, g: streams → none, i: streams → none}` | input format (output ABI: output dtype = input dtype) | compute | writer | pass 2 | **Not shared** (Perf 1: group B dissolved with `cb_x_squared`). Perf 2 (`dram_dynamic_balance`): the packer fills whichever of (5) / `cb_output_b` (27) has a free chunk slot, so the old 2-chunk ring is now split 1 + 1 (or 2 + 1) across the two DM RISCs. |
| `cb_neg_one` (6) | 1 (constant) | 1 | `{n: streams → none, ht: streams → none, wt: streams → none, g: streams → none, i: streams → none}` | Float16_b (exact −1) | compute (`FillScalar(−1)` once per kernel, unit roots only) | compute (root) | whole kernel | **Not shared.** Perf 2 (`combine_tail`): in0 of the root finalize, `−k = (−1) × [k row; zeros]` and the sender sum `(−1) × gathered`, replacing the ones tiles (17). Pass 2 no longer reads it (Perf 2 `normalize_bcast_srcb` seeds DEST with `0 − b'`). |
| `cb_sum_acc` (7) | `W` (alias group E, with `cb_chan_scale`) | `W`: every channel's running Σ(x−k) is live across the windows | `{n: streams → 1, ht: streams → (accumulates over B chunks), wt: spans → W, g: streams → none, i: streams → none}` | Float32 + `UnpackToDestFp32` (an exact reload; a TF32 reload biases the sum by about `B·2⁻¹²`) | compute | compute | pass 1 spill between DEST windows (multi-window blocks only), then the publish | **Shares** with `cb_chan_scale` (group E). The publish reads accumulator tile i and packs chan tile i over the same bytes (in-place lockstep). Perf 1: a single-window block (sharded `K == B`) never spills: the column collapse packs straight to the chan CBs. The `−n·k` seed (old CB 23) is gone: the pilot row holds `−k`, so DEST accumulates `x + (−k)` directly. |
| `cb_sumsq_acc` (8) | `W` (alias group C, with `cb_chan_work`) | `W` | `{n: streams → 1, ht: streams → (accumulates over B chunks), wt: spans → W, g: streams → none, i: streams → none}` | Float32 + `UnpackToDestFp32` | compute | compute | pass 1 (Σ x·(x−k)) spill, then the publish (→ `cb_chan_work`) | **Shares** with `cb_chan_work` (group C): the same in-place lockstep publish as group E. |
| `cb_chan_scale` (9) | `W` (alias group E) | `W` | `{n: streams → 1, ht: streams → none, wt: spans → W, g: streams → none, i: streams → none}` | Float32 | compute | compute | Σ(x−k): publish → collapse. Then a = rstd × gmap (expand matmul) → end of pass 2. | **Shares** with `cb_sum_acc` (group E) and with itself across the two sequential lifetimes. `a` is live through all of pass 2 together with `b'`, the input views and the output. |
| `cb_chan_work` (10) | `W` (alias group C) | `W` | `{n: streams → 1, ht: streams → none, wt: spans → W, g: streams → none, i: streams → none}` | Float32 | compute | compute | Σx(x−k): publish → collapse. Then b' = [mean·rstd, e] × [gmap; bmap] (expand matmul) → end of pass 2. R13: rows 0..15 hold b′ = mean·rstd·γ − β (the folded normalize's seed), rows 16..31 b″ = (mean − k)·rstd·γ − β (the centred one's) | **Shares** with `cb_sumsq_acc` (group C). Perf 1: the expand writes b' in one matmul, so the `m = mean·a` hand-off view (old CB 11) is gone. |
| ~~`cb_chan_shift` (11)~~ | **deleted (Perf 1)** | — | — | — | — | — | — | The expand matmul emits b' directly; no `m = mean·a` intermediate. |
| `cb_group_map` (12) | `W` | `W` (all map tiles are read by every collapse and expand) | `{n: streams → none, ht: streams → none, wt: spans → W, g: spans → G_core (lanes in a tile), i: streams → none}` | Float16_b (exact 0/1 values; dataflow-generated) | reader | compute | whole kernel (block-invariant) | **Not shared.** It is a constant used by every block's collapse and expand (matmul in1 with NoWaitNoPop). |
| `cb_gamma_rows` (13) | `(HAS_GAMMA + HAS_BETA)·W` pages of `amap_tile` (iff γ; β-only is refused) | all: the reader builds both maps in the combine's stall shadow, ahead of the expand | `{n: streams → none, ht: streams → none, wt: spans → W, g: spans → G_core (gamma map rows), i: streams → none}` | map format `amap_dtype`: Float16_b / Float32 are γ/β's own bytes, word-copied (R4); bfloat8_b γ/β becomes Float16_b, decoded by the reader (R7) | reader | compute | load (stall shadow) → expand | **Not shared.** Perf 1: the expand matmul's in1, `[group lane × channel]` per tile: W gamma-map tiles (`gamma[c]` at row `g(c)`, column `c`'s lane), then W beta-map tiles (row 0 = `−beta[c]`). Same bytes as the old γ rows + β rows (14). |
| ~~`cb_beta_rows` (14)~~ | **deleted (Perf 1)** | — | — | — | — | — | — | The beta map rides behind the gamma map in (13). |
| `cb_local_partials` (15) | `2·NSEG` (R3; `NSEG` = image segments of a core's shard, 1 for even shards and DRAM) | `2·NSEG` | `{n: spans → NSEG segments, ht: streams → none, wt: streams → none (collapsed), g: spans → G_core, i: streams → 1 slot}` | Float32 | compute | writer | collapse → gather | **Not shared** (Perf 2: its group-D partner `cb_mr_e` (18) is gone). R3: one `[Σ(x−k), Σx(x−k)]` pair per image segment; a shard straddling an image boundary sends each segment to its own image's gather slot. |
| `cb_gathered_partials` (16) | `2R·NU` (a constant slot count: `R = ceil(gr·cpi/32)`; sharded R3: `R = ceil(gr·unit cores/32)`, `NU` = images per statistic unit; `gr` = gathered rows per sender: 2 = each lane's hi + lo rows on an exact-moments plan (R13 debug), 1 otherwise) | `2R·NU` | `{n: spans → NU (one slot block per image of the unit), ht: streams → none, wt: streams → none, g: spans → G_core, i: spans → cpi (R tile rows)}` | Float32 (an fp32 payload from DEST, moved by the NoC) | writer | compute | combine (root); remote rows can land any time after a sender's collapse | **Not shared.** It is a remote-written landing zone: senders write it at times set by *their* progress, which overlaps this core's pass 1. The remote-address invariant also requires capacity = quantum = 2R, and an alias group would force a common `total_size`. |
| ~~`cb_ones_tiles` (17)~~ | **deleted (Perf 2)** | — | — | — | — | — | — | The sender sum uses the −1 tile (6) as in0 (`combine_tail` fraw); the finalize gets `−inv_n`. |
| ~~`cb_mr_e` (18)~~ | **deleted (Perf 2)** | — | — | — | — | — | — | The finalize emits `mean·rstd` itself and the stats multicast carries `[rstd, mean·rstd, e]`, so the expand reads its in0 straight from `cb_group_stats` (20). Group D is now `cb_local_partials` alone. |
| `cb_stats_out` (19) | `2·NU` (R3) | `2·NU` | `{n: spans → NU, ht: streams → none, wt: streams → none, g: spans → G_core, i: streams → none}` | Float32 | compute | writer | finalize → mcast (root) | **Not shared.** It is concurrent with `cb_group_stats`, because the root's mcast/local copy reads it while that CB is being written. It must also not join group D, because the finalize chain reads `cb_group_sums` while packing this CB. |
| `cb_group_stats` (20) | `2·NU + 1` (R3) | `2·NU + 1` | `{n: spans → NU, ht: streams → none, wt: streams → none, g: spans → G_core, i: streams → none}` | Float32 | writer | compute | mcast landing → expand | **Not shared.** It is a remote-written landing zone (the root sets the write time), and the remote-address invariant requires capacity = quantum. Perf 2: `[rstd, mean·rstd, e]`; R13: page 1 holds `mean·rstd` in rows 0..15 and `(mean − k)·rstd` in rows 16..31 (same page count; compute's centred gate reads row 0 of faces 0/1); the multicast carries pages 0–1, page 2 (`e = 1.0`) is written once by the writer and re-credited per block. R3: `[rstd_i, mean_i·rstd_i]` per image of the unit, then `e` (page `2·NU`); a core's pass 2 expands the pair of each of its segments' images. |
| `cb_affine_staging` (21) | 1 page of `staging_bytes()`: `align_up(max(pilot, (HAS_GAMMA + HAS_BETA)·affine_stage_bytes()), 64)` B. `affine_stage_bytes()` is `align_up(P·aff_elem, 64) + 64` for RM γ/β. For TILE γ/β it is `W·aff_tile_stage`: one 64 B row-0 read of faces 0/1 per channel tile, 128 B (R4); bfloat8_b adds the 64 B exponent section, 192 B (R7). The pilot is: interleaved TILE `W·pilot_tile_stage` (one 64 B row-0 read of faces 0/1 per tile: 128 B; bfloat8_b + its exponent section: 192 B, R7), interleaved RM `P·in_elem`, sharded TILE `32·16` (one 16 B slot per group lane), sharded RM `max(2P, pilot_cols·(align_up(2P, 16) + 16))` (R3: one span of stick 0 per source column of the unit) | 1 | `{n: streams → none, ht: streams → none, wt: spans → W (the slice's P channels), g: spans → G_core (pilot), i: streams → none}` | raw bytes (dataflow-only payload) | reader | reader | pilot (step 0), then the k stick (sharded RM staged rows) or the k row (R5, DRAM `hw_non_aligned`: `P` lanes in the input format, `P·in_elem` B ≤ the pilot's `W·128` B TILE / `P·in_elem` B RM), then the affine slices — disjoint in time | **Shares** with itself across the sequential reader-only uses. R5's k row is built only after the pilot is extracted to `kv`, and it is consumed by the k-fill's write barrier before the affine reads, which are issued after the last pass-1 push. Not shared with another CB: it is the copy source for (13) while (13) is built. ≤ 3 KB for every golden geometry (largest: the whole-width 7×8 RM unit, `pilot_cols = 7`, 2 688 B), non-tile page size. |
| `cb_output_rm` (1) | sharded RM only: **the output shard** (zero-copy, `cb_descriptor_from_sharded_tensor`; 2 KB views over `sh·sw·2` B). In place (R2): **the input shard** — the same bytes as `cb_input_rm` | the whole shard | `{n: streams → 1, ht: spans → rows_core (B chunks of h), wt: spans → the shard width, g: streams → none, i: streams → none}` | Float16_b (output ABI) | compute (untilize) | writer (credit drain only, no NoC) | pass 2 | **Not static CB space** — borrowed from the output tensor (in place: from the input tensor, so it **shares** the shard with `cb_input_rm`: pass 2 untilizes a chunk only over rows already tilized — in pass 1 for resident chunks, just before for re-tilized ones). Pass 2 untilizes each normalized chunk straight into the shard rows it came from. R3: the shard CBs' `total_size` is floored to whole 2 KB pages (a ragged RM shard, e.g. 171×160 sticks, is not a page multiple). The whole pages cover every whole tile row the FIFO walks; the bytes past them belong to the shard's partial last tile-row position, which is staged (25/26: read and written back by NoC copies, never through the shard CB). |
| `cb_pilot_rows` (22) | `W` | `W` (row 0 of each tile: `−k` of the lane's group; rows 1..31 zero) | `{n: streams → 1 per block, ht: streams → none, wt: spans → W, g: spans → G_core (one k per group), i: streams → none}` | Float16_b (`k` is a data sample, exactly bf16; the sign flip is exact) | reader | compute | pass 1 (the moments walk's srcB row broadcast; R13: the last window's `MOVB2D` copy of `−k` into DEST slot 3 for the fp32 shift correction) **and pass 2** (R13: the centred normalize's `add_tiles_bcast_rows` srcB, `d = x + (−k)`); popped at the block's end | **Not shared.** Live through every pass-1 chunk and, since R13, through pass 2 (one block's lifetime): the centred normalize needs `−k` after the combine. Nothing could alias it in pass 2 anyway (no CB of disjoint lifetime is W bf16 pages), so the L1 total is unchanged; the reader builds the next block's pilot only after this block's pop (one block per core when sharded). Perf 1: one copy (the `m`-fold replication went with the chain), and it holds `−k`. |
| ~~`cb_sum_seed` (23)~~ | **deleted (Perf 1)** | — | — | — | — | — | — | DEST accumulates `x + (−k)` from zero; no `−n·k` seed. |
| `cb_group_shift` (24) | 1 page of 4 KB | 1 (lane g = `k_g` in row 0; rows 1..31 zero) | `{n: streams → 1, ht: streams → none, wt: streams → none, g: spans → G_core, i: streams → none}` | Float32 (Perf 2: no longer `UnpackToDestFp32`; it is matmul in1) | reader | compute (root finalize) | block start → finalize (root); allocated on every core (uniform CB layout) | **Not shared.** Perf 2: zeroed once from MEM_ZEROS at the first pilot step, row 0 rewritten and pushed at each pilot step; the finalize forms `−k` on every row as `(−1) × [k row; zeros]`, so nothing is replicated. |
| `cb_output_b` (27) | DRAM only: `T` pages of `in_tile` (`OUT_READER_CHUNKS = 1`) | 1 chunk | same as (5) | input format (output ABI) | compute | reader | pass 2 | **Not shared.** Perf 2 (`dram_dynamic_balance`): the reader's share of the pass-2 output, written to DRAM on the reader's NoC. |
| `cb_out_seq_a` (28) / `cb_out_seq_b` (29) | DRAM only: 8 pages of 16 B each (uint32) | ≤ 2 + the writer's depth | `{n: streams → 1, ht: streams → 1 per chunk, …}` | UInt32 | compute (packer) | writer (28) / reader (29) | pass 2 | **Not shared.** The pass-2 index of each chunk packed into (5) / (27); `0xFFFFFFFF` closes the block. 128 B each. |
| `cb_rm_stage_in` (25) | sharded RM, iff any staged row: `(n_staged + 1)·W` (alias group F; `n_staged` = the most staged tile rows of any core) | `n_staged·W` staged rows + `W` k-fill template | `{n: spans → NSEG (a staged row may mix two images' rows), ht: spans → n_staged tile-row positions, wt: spans → W, g: streams → none, i: streams → none}` | Float16_b (input bytes) | reader (local NoC copies: template prefix + shard sticks + template suffix) | compute (tilize, `OP_STAGED` op words) | pass 1 | **Shares** with `cb_rm_stage_out` (group F): pass 1's staged inputs are tilized into the ring before pass 2 untilizes anything. A staged row = one tile-row position whose sticks are partial (padded last row) or mixed between two images; every stick that is not the row's own is the k stick (`x − k = 0`, `x·(x − k) = 0`: contributes nothing to either moment). |
| `cb_rm_stage_out` (26) | same allocation as (25) (alias group F) | `n_staged·W` | same as (25) | Float16_b (output ABI) | compute (untilize of a staged row) | writer (copies the row's valid sticks back into the output shard) | pass 2 | **Shares** with (25) (group F, disjoint lifetimes). Not the output shard directly: an untilized staged row is a full `W·32`-stick tile row, wider than its valid shard rows. |

### Deviations from the planner's inventory (implementation)

| Change | Why | L1 effect |
|--------|-----|-----------|
| `cb_input_stream` (1) + `cb_input_resident` (2) / `_keep` (3) → one input ring with views (2) / (3) | One producer and one consumer site per view; pass-2 order falls out of FIFO order; halves the input-side helper instantiations (`--dev` kernel-config ring) | none (same bytes: `K_alloc·T + STREAM·(TILE·D_IN + RM)·T`) |
| Last-chunk reduce variants → accumulate every chunk + one exact publish copy | Halves the reduce instantiations (`--dev` kernel-config ring) | none (accumulators were already W pages; lifetime extends over the last chunk) |
| `UnpackToDestFp32` on `cb_group_sums` (18) | finalize reloads Σx / Σx² with `CopyTile`; a TF32 reload would round them | none |
| Writer split by role (`IS_ROOT` CT arg, two kernel binaries) | the member binary carries no zero-fill / sender code | none |
| R1: pilot shift `k` per group (22), exact `−n·k` seed (23), root group shift (24) | shifted moments Σ(x−k), Σx·(x−k): the variance cancellation scales with `|mean|·std`, not `mean²` | `+2 KB·W + 4 KB·W + 4 KB` |
| R1: accumulators alias the chan CBs (groups E, C) | the publish copy is an in-place lockstep hand-off (tile i read, tile i packed) | `−8 KB·W` (pays for the R1 additions) |
| R1: compute split by role (`IS_ROOT` CT arg) | the root-only combine/finalize is not in the member binary; keeps the RM root binary inside the kernel-config ring under `--dev` | none |
| R1: two-op per-chunk chains blocked over the DEST window (`CHAIN_BLOCK = DEST_AUTO_LIMIT`, `PerBlockSize` pack) | one FPU init per element per window instead of per tile | none (`cb_x_squared` / `cb_output_tiles` capacity `T ≥` the window) |
| R1: pilot rows replicated `m = pilot_repeat(W, h)` times (pass 1); `W = 1` pass 2 walks the chunk as `tiles(rows)` with `Scalar` a / b′ | the chain's DEST window only spans one walk row, so at `W < 4` it never filled (flux1 1M×64 at W = 1: 912 → 869 µs) | `+2 KB·(m−1)·W` (≤ 6 KB, only at `W < 4`) |
| R2: in place — the output CBs (`cb_output_tiles` TILE / `cb_output_rm` RM) are borrowed from the **input** shard | the result overwrites the input; no second shard exists | `+sh·sw·2 B` of budget (the output shard is no longer subtracted) |
| R2: sharded RM residency solved as `K_full` (stream-free footprint) first, `K_part` (with the stream slot) only when `K_full < B` | R1 solved every `K` against the streaming footprint, so a shard whose whole tilized copy fit was planned one chunk short and re-tilized it in pass 2 (same ring bytes) | none (same ring bytes; 16384×640 in place 91.5 → 86.9 µs) |
| Perf 1: x·(x−k) intermediate (4), sum seed (23), reduce scaler, group sums (18), chan shift (11) deleted; −1 tile (6) | moments accumulate in DEST; finalize inside the sender-sum DEST window; expand as two matmuls; pass 2 as two accumulating multiplies | `−4 KB·T − 4 KB·W − 4 KB` (+ `−2 KB·(m−1)·W`) |
| Perf 1: β rows (14) folded into (13) as the beta map; `cb_mr_e` (18) a view on the local partials (group D) | the expand's in1 is one `[gmap; bmap]` block, in0 `[mean·rstd, e]` | none |
| Perf 1: sharded paths allocate no output ring (TILE: output shard; RM: pack-untilize into the shard) | no tile copy of the output | `−2 KB·D_OUT·T` on sharded |
| Perf 2: ones tiles (17) and `cb_mr_e` (18) deleted; `cb_group_stats` (20) 3 pages; −1 tile (6) moves to the root finalize | the finalize uses (−1) as in0 and emits `mean·rstd`; the expand reads `[rstd, mean·rstd, e]` from (20) | `−2 KB·R + 4 KB` |
| Perf 2: DRAM output split into the writer's share (5) and the reader's (27), with sequence CBs (28, 29) | each DM RISC writes its pass-2 share on its own NoC | `+256 B` (+ `2 KB·T` when the writer's share takes a spare chunk) |
| R3: combine CBs per image / segment — (15) `2·NSEG`, (16) `2R·NU`, (19) `2·NU`, (20) `2·NU + 1` | a statistic unit (column cluster × image band) may hold `NU` images and a shard `NSEG` image segments; one gather slot block, finalize and stats pair per image | `+4 KB·(2·(NSEG−1) + (2R + 4)·(NU−1))`; 0 for even shards and DRAM (`NU = NSEG = 1`) |
| R3: staged RM tile rows, alias group F (25 / 26) | a partial (padded last row) or image-mixed tile-row position cannot be tilized from the shard in place: the reader builds it k-filled, pass 2 untilizes it into (26) and the writer copies the valid sticks back | `+2 KB·(n_staged + 1)·W`, only when a core has such a row |
| R3: sharded RM ring = every piece's tile rows (the ops path, even shards too) | op words walk a core's pieces (whole tile-row runs, staged rows, segment ends) from one FIFO; one chunking path for even and ragged shards | none for even shards (the same `K = B` ring) |
| R3: sharded pilot from the unit's source columns — RM one span of stick 0 per source column, TILE one 16 B slot per group lane (21) | groups straddling core columns take `k` from the column holding their first channel | (21) = `max(pilot, affine)`: unchanged for single-column units (the γ/β slices dominate: 8×8 RM 1024×1280 stays 768 B); whole-width RM units grow it to `pilot_cols·(align_up(2P,16) + 16)` (7×8 RM 1024×1280: 896 → 2 688 B; 6×8 RM 4096×640: 640 → 1 472 B) |
| R3: shard CB `total_size` floored to whole 2 KB pages | ragged RM shards are not page multiples | none |
| R5: `hw_non_aligned` via a reader k-fill of each image's last tile row (pad rows `HW % 32 .. 31` of its pass-1 copy ← the group pilot `k`), not the planned `ReducePartialScaler` | Perf 1 replaced the moment reduces with a raw FPU DEST accumulation of `x − k` and `x·(x − k)`. A k row adds exactly 0 to both, so compute is unchanged and there is no reduce variant to add to the `--dev` text | none (the k row is built in `cb_affine_staging` (21), within its existing size) |
| R6: `c_non_aligned` — `S = ceil(C/lcm(Cg,32))`, `W = min((S/gx)·span_tiles, Wt)`; a row's last slice is partial (`vc_last` channels in `ceil(vc_last/32) ≤ W` tiles); pad lanes zeroed by compute's `COL_MASK` lane select, not by the map's channel bound | TILE pad channels may be NaN, and `NaN·0 = NaN` in the collapse matmul, so a select is needed. Every CB stays sized by the slice's `W` / `P = 32·W`. The partial slice fills a prefix of the same pages (`vc_last ≤ P`). | none (no CB added or resized. The descriptor sizes every buffer by `W`, as for an aligned slice of `W` tiles.) |
| R13: `cb_pilot_rows` (22) held through pass 2; DEST slot 3 of the moments window holds `−k` (pass 1, last window) | the fp32 shift correction `Q2 = Q + (−k)·S` before the collapse needs `−k` per lane in DEST; the centred normalize `(x − k)·a − b″` (gated, `|mean|·rstd > 4`) needs the pilot in pass 2 | none (CB 22 keeps its `W` bf16 pages; its lifetime grows to the block. DEST slot 3 is in the half-sync window: no L1) |

### Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `W = Wt_core` | `1 ≤ W`, and `F_fixed(W, T, R) ≤ L1_budget` | `_choose_gx` admits only the `gx` that satisfy it; otherwise `NotImplementedError` (regime `cross_column_group_combine`). |
| `G_core` | `≤ 32` | `_choose_gx` (one tile row of lanes) |
| `h = chunk_ht` | `1 ≤ h ≤ rows_core_max` | `h = clamp(floor(CHUNK_TILES_TARGET / W), 1, rows_core_max)` |
| `T = h·W` | `T ≤ max(CHUNK_TILES_TARGET, W)` | from `h` |
| `CHUNK_TILES_TARGET` | 32 (host constant; `TUNING_OVERRIDES["chunk_tiles_target"]`) | — |
| `B = ceil(rows_core / h)` | unbounded op extent; appears only through `K_alloc = min(B_max, K_max)` | residency predicate |
| `K_max` | `floor((L1_budget − F_fixed)/(in_tile·T))` (R4: `in_tile` = 2 KB bf16 / 4 KB Float32 input; R7: 1 088 B bfloat8_b) | closed form below |
| `K_alloc` | `min(B_max, K_max)`, or `min(override, K_max)` | residency predicate (`dram_resident` iff `B_max ≤ K_max`) |
| `cpi` | `1 ≤ cpi ≤ P` | Work Distribution |
| `R = ceil(gr·cpi/32)` | `≤ ceil(gr·P/32)` (≤ 5 for P ≤ 160 at `gr = 1`, ≤ 10 at `gr = 2`) | from `cpi`, `gr` (`GATHER_ROWS_CHOICES = (2, 1)` on an exact plan: the first that leaves a feasible plan) |
| `D_IN`, `D_RM`, `D_OUT` | 2, 2, 2 (host constants) | — |
| `HAS_GAMMA`, `HAS_BETA`, `RM`, `TILE` | 0/1 | the call |
| `STREAM` | `[B_max > K_alloc]` | residency predicate |
| `L1_budget` | `l1_cb_budget(device)` = `ttnn.get_memory_view(device, L1).total_bytes_per_bank` (L1 end − allocator base; 1 460 288 B on BH, 1 393 056 B on WH — Refinement 20), capped at the lowest live L1 buffer offset in the view's block table. **Verifier fix:** the planner's `ttnn.get_max_worker_l1_unreserved_size()` is measured from the KERNEL_CONFIG base and includes the 70 688 B (BH; 70 656 B on WH) kernel-config ring that sits below the allocator base, so every shape solved to within 70 KB of it overflowed L1 (6 DRAM perf cases OOMed by 9–54 KB). The block-table cap excludes caller-owned L1 tensors (an R1 shard) automatically; CBs borrowed from a shard are not static CB space. | device query |

### Per-core footprint

```
F = in_tile · [ RM·¬SHARDED·D_RM·T
                + ¬(SHARDED ∧ TILE)·ring(T, K_alloc, STREAM)
                + [sharded RM ∧ staged] · (n_staged + 1)·W ]
  + 2 KB · [ 1 + 2·W ]
  + amap_tile · W·(HAS_GAMMA + HAS_BETA)
  + ¬SHARDED · (in_tile·(D_OUT + [out_writer_chunks = 2])·T + 2·128 B)
  + 4 KB · [ 2·W + 2·R·NU + 2·NSEG + 4·NU + 2 ]
  + staging_bytes() B
```
(Perf 1: the `4 KB·T` x·(x−k) intermediate (group B), the `+W` sum seed (23), the `m`-fold pilot replication and the
reduce scaler are gone; the `1` is now the −1 tile (6); the output ring exists only on DRAM (sharded TILE packs into
the output shard, sharded RM pack-untilizes into it). Perf 2: the `R` ones tiles (17) and `cb_mr_e` (18) are gone,
`cb_group_stats` has 3 pages (`+1` in the 4 KB term); on DRAM the output is split into the writer's share (5) and the
reader's (27) plus two 128 B sequence CBs, and the writer's share takes a second chunk only when one is spare after
the resident ring (`plan_or_raise`). `footprint_bytes()` in the descriptor is the executable form.
Refinement 1 history: `W·(1 + …)` → `W·(1 + m + …)` added the pilot rows; the accumulators alias the chan CBs.
R3: the combine CBs scale with `NU` (images per unit) and `NSEG` (segments per core) — `2R + 8` at `NU = NSEG = 1` —
and group F adds the staged RM tile rows; `staging_bytes()` is the (21) formula in the CB table.
R4: the input-format pages (RM sticks, ring, staged rows, output shares) are charged at `in_tile`, the γ/β maps at
`amap_tile`; the map, pilot rows and −1 tile stay 2 KB. At bf16 / bf16 γ/β every term is the R3 value.)

What each 4 KB term covers:

| Term | Buffers |
|------|---------|
| `2·W` | group E (`cb_sum_acc` / `cb_chan_scale`), group C (`cb_sumsq_acc` / `cb_chan_work`) |
| `2·R·NU` | `cb_gathered_partials` |
| `2·NSEG` | `cb_local_partials` |
| `4·NU + 2` | `cb_stats_out` (`2·NU`) + `cb_group_stats` (`2·NU + 1`) + `cb_group_shift` (1) |

### Block-sharded footprint (Refinement 1)

The input and output shards are caller-owned L1 buffers, not static CB space: `l1_cb_budget(device)` is capped
below the lowest live L1 buffer, and `_plan_sharded` subtracts the output shard (allocated after the plan).
Zero-copy CBs over the shards (`ttnn.cb_descriptor_from_sharded_tensor`):

| Layout | Input shard backs | Output shard backs | Static CBs dropped from `F` |
|--------|-------------------|--------------------|-----------------------------|
| TILE | the input ring, both views (2)/(3): `K = B`, the whole shard is resident | `cb_output_tiles` (5) | the ring and group B's output half (`x·(x−k)` keeps its own `4 KB·T`) |
| RM | `cb_input_rm` (0), stick pages viewed as 2 KB tile pages (`k = lcm(sw,32)/sw` sticks per virtual tile row) | `cb_output_rm` (1) — pass 2 untilizes into it | `cb_input_rm`'s `D_RM·T`; the tilized ring stays (`K_alloc·T`, `K_max` re-derived against the budget left beside both shards) |

### Ragged shards (Refinement 3)

A statistic unit is a **column cluster × an image band**: single core columns when every core-column boundary is a
group boundary (`sw % Cg = 0`), else the whole grid width (groups straddle columns: `cross_column_group_combine`);
grid rows split into bands only where a core-row boundary is an image boundary (a shard that straddles images stays
in one band and holds `NSEG` segments). `R = ceil(gr·unit cores / 32)` (`gr = 1`: a sharded input is bf16, whose plan is
never exact unless tuning pins it). The unit root gathers `R` slot rows per image,
finalizes `NU` images and multicasts `[rstd_i, mean_i·rstd_i]·NU + e` to the unit rectangle.

Every ragged golden geometry, from `_plan_sharded` (BH, γ+β, in place; footprint = static CBs, the shard excluded):

| Geometry | Layout | Shard (last row / col) | Unit | `NU`, `NSEG`, `R` | `W`, `h` | Group F pages | (21) B | Footprint |
|----------|--------|------------------------|------|-------------------|----------|---------------|--------|-----------|
| 1×1×4096×960, 8×8 | TILE | 512×128 (col 64) | whole width × 8 rows (`Cg = 30`) | 1, 1, 2 | 4, 16 | — | 640 | 117 376 B |
| 1×1×4096×1152, 8×8 | TILE | 512×160 (col 32) | whole width × 8 rows (`Cg = 36`) | 1, 1, 2 | 5, 16 | — | 768 | 133 888 B |
| 1×1×1024×1920, 8×8 | TILE | 128×256 (col 128) | whole width × 8 rows (`Cg = 60`) | 1, 1, 2 | 8, 4 | — | 1 152 | 183 424 B |
| 1×1×1024×1280, 7×8 | RM | 128×184 (col 176) | whole width × 8 rows (`Cg = 40`) | 1, 1, 2 | 23, 1 | — (lane mask) | 2 688 | 477 824 B |
| 1×1×1024×1280, 7×8 | TILE | 128×192 (col 128) | whole width × 8 rows | 1, 1, 2 | 6, 4 | — | 896 | 150 400 B |
| 1×1×1024×1280, 8×7 | RM | 147×160 (row 142) | 1 column × 7 rows | 1, 1, 1 | 5, 5 | 10 | 768 | 197 376 B |
| 1×1×1024×1280, 8×7 | TILE | 160×160 (row 64) | 1 column × 7 rows | 1, 1, 1 | 5, 5 | — | 768 | 125 696 B |
| 1×1×4096×320, 8×7 | RM | 586×40 (row 580) | 1 column × 7 rows | 1, 1, 1 | 5, 5 | 10 | 384 | 196 992 B |
| 1×1×4096×640, 6×8 | RM | 512×112 (col 80) | whole width × 8 rows (`112 % 20 ≠ 0`) | 1, 1, 2 | 7, 8 | — (lane mask) | 1 472 | 282 048 B |
| 2×1×256×1280, 8×3 | RM | 171×160 (row 170) | 1 column × 3 rows (no core-row boundary is an image boundary) | 2, 2, 1 | 5, 6 | 20 | 768 | 271 104 B |
| 2×1×256×1280, 8×3 | TILE | 192×160 (row 128) | 1 column × 3 rows | 2, 2, 1 | 5, 6 | — | 768 | 158 464 B |
| *even reference* 1×1×1024×1280, 8×8 | RM / TILE | 128×160 | 1 column × 8 rows | 1, 1, 1 | 5, 4 | — | 768 | 166 656 / 125 696 B |

Every ragged geometry fits with ≥ 0.9 MB to spare. The largest is the 7×8 RM whole-width unit: `k = lcm(184, 32)/184 = 4`
sticks per virtual row make `W = 23`, and every `W`-scaled CB (groups E / C, map, pilot rows, γ/β maps, ring) grows with it.

The padded last row / column costs no L1: TILE contributes whole valid tiles only (`vrows`, `vc/32`), RM masks the
padded lanes after the column collapse (`col_mask`) and stages a partial last tile row.

### In place (Refinement 2)

The output tensor **is** the input tensor: `cb_output_tiles` (TILE) / `cb_output_rm` (RM) are
`cb_descriptor_from_sharded_tensor(input)`, the same bytes as the input ring (TILE) / `cb_input_rm` (RM). No CB is
added; the plan's budget simply stops subtracting an output shard:

`L1_budget(in place) = l1_cb_budget(device)` (already capped below the input shard) vs
`l1_cb_budget(device) − align_up(sh·sw·2, 64)` out of place.

Write ordering (why no extra buffer is needed): TILE pass 2 packs tile i over the tile i it just unpacked (unpack →
math → pack per tile; the unpacker only runs ahead onto tiles not yet packed). RM pass 2 untilizes a chunk only over
rows already tilized: resident chunks in pass 1, re-read chunks by the `tilize_chunk` right before. The column
members read the pilot from the root's shard at step 0, which precedes their gather and so the root's pass 2.

**Residency (RM).** `K_full = floor((L1_budget − F(K = 0, STREAM = 0)) / (2 KB·T))`; if `K_full ≥ B` the shard is
fully resident (`K = B`, no stream slot). Otherwise `K = K_part = floor((L1_budget − F(K = 0, STREAM = 1)) / (2 KB·T))`
(the ring also holds the re-tilized chunk in flight). R1 used `K_part` for both, one chunk short whenever the whole
copy fit with less than one chunk to spare.

Worked fits (BH, 8×8, γ+β, RM, `L1_budget` on an otherwise empty L1 = 1 460 288 B minus the input shard):

| Case | Shard | `k`, `W`, `rows_core` | `L1_budget` | `F(h)` with `K = B` | Chosen | Footprint / margin |
|------|-------|-----------------------|-------------|---------------------|--------|--------------------|
| `unet_rm_ip_16384x640` | 2048×80 = 320 KB | 2, 5, 32 | 1 132 608 B | `471 552 + 20 480·h` | `h = 32` (`T = 160`), `B = 1`, `K = 1` | 1 126 912 B / 5 696 B |
| `unet_rm_ip_16384x960` | 2048×120 = 480 KB | 4, 15, 16 | 968 768 B | `840 320 + 61 440·h` | `h = 2` (`T = 30`), `B = 8`, `K = 8` (`h = 4` needs 1 086 080 B) | 963 200 B / 5 568 B |

(Pre-Perf 1 fits; Perf 1 deleted the `4 KB·T` term, so both shapes now fit with more margin.) The `h` term was the Float32 x·(x−k) intermediate (group B, `4 KB·T`). At `h = 32` it is 640 KB, twice the shard —
the largest single buffer of the in-place RM footprint, and the lever if a later refinement wants L1 back (a smaller
`h` trades it for more chunks). Out of place neither shape is a TARGET cell: 16384×640 plans `h = 16, K = B = 2`
(804 928 B budget); 16384×960 does not fit beside two 480 KB shards.

Chunk = the per-core block: `h` is the coarsest divisor of the shard's tile rows whose fully-resident footprint
fits (the whole shard whenever it fits — every model geometry in `feature_spec`); `chunk_tiles_target` caps it.
RM falls back to partial residency (`K < B`, head chunks re-tilized from the input shard in pass 2) only when no
fully-resident chunk fits.

`F_fixed` is `F` with `K_alloc = 0` and `STREAM = 1`. That gives `K_max = floor((L1_budget − F_fixed)/(in_tile·T))`, so the residency is the *only* term solved against the budget.

**Float32 input (R4).** A resident chunk costs `in_tile·T`, twice the bf16 cost, so `K_max` roughly halves. The block
knobs are unchanged: `gx`, `h` and `T` come from the same `_choose_gx` solve. Measured plans (BH, γ+β Float32,
TILE):

| Case | bf16 `K` / `B_max` | Float32 `K` / `B_max` | Float32 footprint |
|------|--------------------|-----------------------|-------------------|
| `vae_dram_65536x512` | 10 / 10 (resident) | 5 / 10 (`ρ = 0.5`) | 1 397 120 B |
| `refiner_dram_16384x1152` | 7 / 7 | 7 / 7 (resident) | 1 335 936 B |
| `flux1_dram_16384x256` | 2 / 2 | 2 / 2 (resident) | 494 464 B |
| `vae_dram_1048576x128` | 16 / 38 | 6 / 38 | 1 403 776 B |

**bfloat8_b input (R7).** A resident chunk costs `1 088·T` B, 0.53× the bf16 cost, so `K_max` grows by about 1.9×. The
block knobs `gx`, `h` and `T` are unchanged. Measured plans (BH, γ+β TILE in the input's dtype):

| Case | bf16 `K` / `B_max` | bfloat8_b `K` / `B_max` | bf16 footprint | bfloat8_b footprint |
|------|--------------------|-------------------------|----------------|---------------------|
| `vae_dram_65536x512` | 10 / 10 | 10 / 10 | 1 036 544 B | 638 208 B |
| `vae_dram_262144x256` | 16 / 19 (`ρ = 0.16`) | 19 / 19 (resident) | 1 428 736 B | 884 480 B |
| `refiner_dram_16384x1152` | 7 / 7 | 7 / 7 | 745 984 B | 487 936 B |
| `mochi 4×6360×768` | 8 / 8 | 8 / 8 | 983 296 B | 732 928 B |

What each term scales with:

| Terms | Scale with |
|-------|------------|
| `K_alloc·T` | residency knob × chunk knob |
| `D·T` terms and the `4 KB·T` group B | chunk knob (`CHUNK_TILES_TARGET`) and buffer depths |
| `W` terms | `gx` choice (channel slice) |
| `R` terms | `cpi` |
| everything else | constant |

Worked examples (BH, `L1_budget` = 1 460 288 B, P = 110; recomputed at Refinement 1 from the descriptor's
`_choose_gx` / `footprint_bytes()`, γ+β, TILE):

| Case | Parameters | `K` / `B_max` | `ρ` (non-resident fraction) | Footprint | Regime |
|------|------------|---------------|-----------------------------|-----------|--------|
| `vae_dram_1048576x128` | gx = 2, W = 2, h = 16, T = 32, cpi = 55, R = 2, m = 2 | 16 / 38 | 0.58 | 1 407 360 B | `dram_partial_resident` |
| `vae_dram_262144x256` | gx = 2, W = 4, h = 8, T = 32, cpi = 55, m = 1 | 16 / 19 | 0.16 | 1 444 480 B | partial |
| `vae_dram_262144x512` | gx = 2, W = 8, h = 4, T = 32, cpi = 55, m = 1 | 14 / 38 | 0.63 | 1 395 840 B | partial |
| `vae_dram_1048576x256` | gx = 2, W = 4, h = 8, T = 32, cpi = 55, m = 1 | 16 / 75 | 0.79 | 1 444 480 B | partial |
| `flux1_dram_1048576x64` | gx = 2, W = 1, h = 32, T = 32, cpi = 55, m = 4 | 17 / 19 | 0.11 | 1 454 336 B | partial |
| `mochi_dram_8x407040x128` | gx = 1, W = 4, h = 8, T = 32, cpi = 13 (104 cores), m = 1 | 16 / 123 | 0.87 | 1 434 240 B | partial |
| `vae_dram_65536x512` | gx = 2, W = 8, h = 4, T = 32, cpi = 55, m = 1 | 10 / 10 | 0 | 1 002 624 B | `dram_resident` |
| `refiner_dram_16384x1152` | gx = 4, W = 9, h = 3, T = 27, cpi = 27, m = 1 | 7 / 7 | 0 | 724 224 B | `dram_resident` |
| `flux1_dram_16384x256` | gx = 4, W = 2, h = 10, T = 20, cpi = 27, m = 2 | 2 / 2 | 0 | 250 240 B | `dram_resident` |

`F_fixed` for `vae_dram_1048576x128` is 358 784 B. Of that, 256 KB is the two `T`-scaled terms: the TILE stream depth
`D_IN·T` (128 KB) and group B `4 KB·T` (128 KB). Those two terms are the residency lever for the streaming rows: one
resident chunk is `2 KB·T` = 64 KB.

### L1 interleaved input / output (Refinement 11)

No CB is added, resized or removed: the L1 interleaved paths run the DRAM interleaved CB inventory unchanged. Neither
tensor is static CB space. Both are caller-visible L1 buffers spread round-robin over the 110 L1 banks (64 on WH, Refinement 20):
`ceil(pages / banks) · in_tile` per bank, where `pages = N·Ht·Wt` TILE pages.

- **L1 input.** The input is live when the plan runs, so `l1_cb_budget(device)` already caps the CBs below it.
- **L1 output.** It is allocated after the plan. `plan_or_raise(out_l1=True)` takes its per-bank bytes
  (`l1_interleaved_bank_bytes`, 64 B-aligned) off the budget, as `_plan_sharded` does for its output shard.
- **Output larger than the free region.** If the output's per-bank bytes exceed the free region below the lowest live
  buffer, the output can only land in a hole above it (the budget is unchanged) or nowhere. In the second case its own
  allocation raises the buffer OOM, which the harness treats as the caller's geometry: `28×6360×768` bf16 / Float32
  needs 2.49 MB per bank. So the plan does not subtract it then.
- **Backstop.** `create_program_descriptor` re-reads `l1_cb_budget` once the output is allocated. If the static CBs
  (`static_cb_bytes`) exceed it, it raises `NotImplementedError`. The CBs never overlap the L1 output.
- **Chunk fallback.** The plan halves `chunk_tiles_target` (down to one tile row of `W` tiles) when no slice count fits
  the budget at the target chunk. This happens only when an L1 output takes most of each bank: bfloat8_b
  `28×6360×768` uses 1.32 MB of the 1.46 MB bank. Plans that fit at the target are byte-identical to before.

XTTS v1 conditioning plans (BH, `[1,1,S,1024]` G = 32, bf16 TILE, γ+β bf16 RM, nothing else live in L1; raw budget
1 460 288 B):

| S | input / output per bank | `L1_budget` (L1 in → DRAM out / L1 in → L1 out) | Plan (both outputs) | Footprint | Margin (L1 out) |
|---|-------------------------|---------------------------------------------------|---------------------|-----------|-----------------|
| 505 | 10 240 B / 10 240 B (512 tiles = 1 MB each) | 1 450 048 / 1 439 808 B | gx = 32, W = 1, h = 3, T = 3, cpi = 3, 96 cores, `K = B = 2`, out share ×2 | 90 624 B | 1 349 184 B |
| 4096 | 77 824 B / 77 824 B (4096 tiles = 8 MB each) | 1 382 464 / 1 304 640 B | gx = 4, W = 8, h = 3, T = 24, cpi = 27, 108 cores, `K = B = 2`, out share ×2 | 421 248 B | 883 392 B |

An L1 output changes no block knob on either shape. The per-core block is fully resident either way (`dram_resident`).

### Height-sharded input and COL_MAJOR orientation (Refinement 12)

No CB is added, resized or removed. A HEIGHT_SHARDED tensor is the block-sharded model with one channel slice
(`gx = 1`, `sw = C`, `gy` = the grid's cores, shard `i` on the `i`-th core in the orientation's order). A COL_MAJOR
block-sharded tensor is the same model with the grid's axes transposed. Both run the block-sharded CB inventory
(R1–R3) at the logical geometry: `W = C/32` (TILE) or `lcm(C, 32)/32` (RM), group lanes `= G ≤ 32`, and
`R = ceil(cores of the unit / 32)` (64 on an 8×8 HS grid with `N = 1`, so `R = 2`). The shards stay caller-owned L1
buffers, outside the CB budget: `l1_cb_budget(device)` is capped below the input shard, and out of place
`_plan_sharded` takes the output shard off it.

Recorded fits (BH, γ+β bf16 RM; footprint = static CBs; budget = the L1 left beside the shards):

| Geometry | Layout, mode | Shard | Plan | Footprint | Budget | Margin |
|----------|--------------|-------|------|-----------|--------|--------|
| OFT stem 1×1×122880×32 G8, HS 5×4 | RM in place | 6144×32 = 384 KB | `W = 1`, `h = T = 192`, `B = K = 1`: the whole tilized copy (192 tiles = 384 KB) resident, stream-free | 452 864 B | 1 067 072 B | 614 208 B |
| OFT stem, same | RM out of place | 6144×32 + an output shard of 384 KB | same plan | 452 864 B | 673 856 B | 220 992 B |
| OFT stem, same | TILE out of place | 6144×32 | `K = B = 1` over the shard (zero-copy ring) | 59 904 B | 673 856 B | 613 952 B |
| unet_3d 1×1×131072×32 G8, HS 8×8 | RM in place | 2048×32 = 128 KB | `W = 1`, `h = T = 64`, `K = B = 1`, `R = 2` | 198 912 B | 1 329 216 B | 1 130 304 B |
| unet_3d, same | RM out of place | 2048×32 + 128 KB | same plan | 198 912 B | 1 198 144 B | 999 232 B |
| 1×1×4096×1024 G32, HS 8×4 (the widest HS cell) | RM out of place | 128×1024 = 256 KB | `W = 32`, `h = 4`, `T = 128`, `K = B = 1` | 833 664 B | 936 000 B | 102 336 B |
| same | TILE out of place | 128×1024 | `K = B = 1` | 571 520 B | 936 000 B | 364 480 B |
| OFT layer4 1×1×480×512 G16, BS COL 5×4 | TILE out of place | 96×128 | logical `gx = 4`, `gy = 5`, `W = 4`, `T = 12` | 109 184 B | 1 411 136 B | 1 301 952 B |
| OFT bn32 1×1×480×256 G16, BS COL 5×4 | RM in place | 96×64 | logical `gx = 4`, `gy = 5`, `W = 2`, `T = 6` | 88 448 B | 1 448 000 B | 1 359 552 B |

The OFT stem is the case native needed `negative_mask` for: its 384 KB shard plus a full 384 KB tilized copy. Here it
plans stream-free with 0.6 MB (in place) / 0.2 MB (out of place) to spare: the shard is not static CB space, and
`W = 1` keeps every `W`-scaled CB (groups E / C, map, pilot rows, γ/β maps) at one tile. The partial-residency path
(`K < B`, whole-tile-row chunks) remains the fallback if a wider stem ever stops fitting.

## Refinement 13 debug — gathered rows per sender (`gr`)

The exact moment combine (`plan.exact_moments`, a Float32 input's default) carries every moment lane through the
collapse and the root's tf32 sender sum as hi + lo. The collapse keeps them in rows 0 / 4 of the local partial tile
(DEST, no CB change). The post-compute transposes lo into row 1, and the gather sends rows 0–1 of each face into
gathered rows `2·slot`, `2·slot + 1`. Only `cb_gathered_partials` grows, to `2·ceil(2·cpi/32)·NU` pages (Float32).

| Plan | `gr` | `R` | `cb_gathered_partials` | Change vs R13 |
|------|------|-----|------------------------|---------------|
| bf16 / bfloat8_b (every perf case) | 1 | `ceil(cpi/32)` | `2R·NU` | none: the R13 footprint, bit for bit |
| Float32, the hi / lo pair fits | 2 | `ceil(2·cpi/32)` | `2R·NU` | `+4 KB·2·(R₂ − R₁)·NU`, 0 when `cpi ≤ 16` (e.g. 1x1x32x128: `cpi = 1`, `R = 1`) |
| Float32, the pair leaves no feasible plan | 1 (folded) | `ceil(cpi/32)` | `2R·NU` | none (the collapse stays exact; only the sender sum truncates) |

Why not the pair on every dtype: on bf16 the extra `R` pushed `flux1_dram_1048576x64` (`cpi = 55`, `R` 2 → 4,
+16 KB) 448 B past the budget, from resident to streaming (+9%). The SFPU splits also cost 1–4% on the short
sharded perf cases. bf16 / bfloat8_b output rounding dominates the truncation the pair removes (changelog).

### Wormhole (Refinement 20)

No CB is added, resized or removed, and no formula above changes: every term is per-core and arch-free. The planner
reads its budget, grid and bank count from the device, so on WH only those inputs differ. The BH column restates the
values used above. All WH numbers are from the WH device (`generated/r20_logs/wh_plans.log`, probe_050 / probe_052).

| Quantity | BH | WH (8×8) | Source |
|----------|----|----------|--------|
| `L1_budget` (empty L1) | 1 460 288 B | **1 393 056 B** | `l1_cb_budget(device)` |
| kernel-config ring below the allocator base | 70 688 B | **70 656 B** | `get_max_worker_l1_unreserved_size() − l1_cb_budget(device)` |
| worker cores `P` | 110 | **64** | `compute_with_storage_grid_size()` |
| L1 interleaved banks | 110 | **64** | memory view `num_banks` |

**Kernel-config ring (WH).** The op's binaries in the production build: DM0 4 232 B, DM1 7 068 B, TRISC0 10 168 B,
TRISC1 9 804 B, TRISC2 11 628 B (42 900 B together), plus runtime args and CB configs. They fit the 70 656 B ring; the
`--dev` build (watcher + asserts, larger binaries) runs the whole unit dir on WH, so the ring holds there too.

**WH-only refusals.** Both are refused by the planner's existing L1 check (`plan_or_raise` → `NotImplementedError`,
"no feasible column-slice count"). Both fit BH's larger L1 (and run there) but not WH's, and native `ttnn.group_norm`
cannot run either on WH:

| Cell | Needed | WH budget | Native on WH |
|------|--------|-----------|--------------|
| bfloat8_b `C` = 2080 / 2112 (65 / 66 channel tiles), `G_core` = 1 / 4 (unit test `test_more_than_64_channel_tiles`) | 1 403 584 – 1 437 184 B static CBs at the minimum chunk | 1 393 056 B | refuses bfloat8_b input ("Input tensor must be BFLOAT16 or FLOAT32") |
| Float32 `(1, 1, 16384, 1152)` G = 32 → L1 interleaved output (22 golden cells: TILE + ROW_MAJOR × 11 affine variants) | output 18 432 tiles / 64 banks × 4 KB = 1 179 648 B per bank, leaving 213 408 B, below every minimum-chunk slice | 1 393 056 B | "Statically allocated circular buffers … clash with L1 buffers" with and without `use_welford` (`generated/r20_logs/native_fp32_16384x1152_l1_out.log`); bf16 controls run |

**WH-only infeasible (uncharged) cells.** The bfloat8_b `28×6360×768` → L1 interleaved output (11 golden cells) needs
2 090 tiles × 1 088 B = 2 273 920 B per bank on WH's 64 banks, more than the whole bank. The output's own allocation
raises the buffer OOM, which the harness skips as the caller's geometry, before any plan runs (on BH it takes 1.32 MB of
the 1.46 MB bank and runs). Float32 (8.56 MB per bank on WH) skips on both archs, as the R11 section says for bf16 /
Float32 on BH.

**WH plans, PERF FOCUS cases** (γ+β bf16, the case's own layout and placement; `ρ = 1 − K/B_max`):

| Case | Plan | `K` / `B_max` | `ρ` | Footprint | `L1_budget` | Margin | Regime |
|------|------|---------------|-----|-----------|-------------|--------|--------|
| `unet_rm_ip_1024x1280` | gx = 8, W = 5, h = 4, T = 20, cpi = 8, 64 cores | 1 / 1 | 0 | 166 656 B | 1 352 096 B | 1 185 440 B | sharded |
| `unet_rm_ip_16384x320` | gx = 8, W = 5, h = 16, T = 80, cpi = 8 | 1 / 1 | 0 | 289 152 B | 1 229 216 B | 940 064 B | sharded |
| `unet_rm_ip_4096x320` | gx = 8, W = 5, h = 4, T = 20, cpi = 8 | 1 / 1 | 0 | 166 272 B | 1 352 096 B | 1 185 824 B | sharded |
| `unet_rm_ip_4096x640` | gx = 8, W = 5, h = 8, T = 40, cpi = 8 | 1 / 1 | 0 | 207 360 B | 1 311 136 B | 1 103 776 B | sharded |
| `unet_rm_ip_1024x640` | gx = 8, W = 5, h = 2, T = 10, cpi = 8 | 1 / 1 | 0 | 145 920 B | 1 372 576 B | 1 226 656 B | sharded |
| `refiner_rm_ip_256x1536` | gx = 8, W = 6, h = 1, T = 6, cpi = 8 | 1 / 1 | 0 | 154 496 B | 1 380 768 B | 1 226 272 B | sharded |
| `refiner_rm_ip_16384x384` | gx = 8, W = 3, h = 32, T = 96, cpi = 8 | 1 / 1 | 0 | 289 152 B | 1 196 448 B | 907 296 B | sharded |
| `unet_rm_ip_16384x640` | gx = 8, W = 5, h = 32, T = 160, cpi = 8 | 1 / 1 | 0 | 453 120 B | 1 065 376 B | 612 256 B | sharded |
| `unet_rm_ip_16384x960` | gx = 8, W = 15, h = 16, T = 240, cpi = 8 | 1 / 1 | 0 | 780 928 B | 901 536 B | 120 608 B | sharded |
| `unet_rm_ip_16384x768` | gx = 8, W = 3, h = 64, T = 192, cpi = 8 | 1 / 1 | 0 | 485 888 B | 999 840 B | 513 952 B | sharded |
| `unet_tile_1024x1280` | gx = 8, W = 5, h = 4, T = 20, cpi = 8 | 1 / 1 | 0 | 125 696 B | 1 311 136 B | 1 185 440 B | sharded |
| `unet_tile_4096x640_4x8` | gx = 4, W = 5, h = 16, T = 80, cpi = 8, 32 cores | 1 / 1 | 0 | 125 696 B | 1 065 376 B | 939 680 B | sharded |
| `vae_tile_16384x512` | gx = 8, W = 2, h = 64, T = 128, cpi = 8 | 1 / 1 | 0 | 76 288 B | 868 768 B | 792 480 B | sharded |
| `vae_dram_1048576x128` | gx = 4, W = 1, h = 32, T = 32, cpi = 16 | 16 / 64 | 0.75 | 1 370 624 B | 1 393 056 B | 22 432 B | `dram_partial_resident` |
| `vae_dram_65536x512` | gx = 16, W = 1, h = 32, T = 32, cpi = 4 | 16 / 16 | 0 | 1 305 088 B | 1 393 056 B | 87 968 B | `dram_resident` |
| `vae_dram_262144x256` | gx = 8, W = 1, h = 32, T = 32, cpi = 8 | 16 / 32 | 0.5 | 1 370 624 B | 1 393 056 B | 22 432 B | partial |
| `vae_dram_262144x512` | gx = 16, W = 1, h = 32, T = 32, cpi = 4 | 16 / 64 | 0.75 | 1 370 624 B | 1 393 056 B | 22 432 B | partial |
| `vae_dram_1048576x256` | gx = 8, W = 1, h = 32, T = 32, cpi = 8 | 16 / 128 | 0.88 | 1 370 624 B | 1 393 056 B | 22 432 B | partial |
| `refiner_dram_16384x1152` | gx = 4, W = 9, h = 3, T = 27, cpi = 16 | 11 / 11 | 0 | 966 144 B | 1 393 056 B | 426 912 B | `dram_resident` |
| `flux1_dram_16384x256` | gx = 8, W = 1, h = 32, T = 32, cpi = 8 | 2 / 2 | 0 | 387 584 B | 1 393 056 B | 1 005 472 B | `dram_resident` |
| `flux1_dram_1048576x64` | gx = 2, W = 1, h = 32, T = 32, cpi = 32 | 16 / 32 | 0.5 | 1 370 624 B | 1 393 056 B | 22 432 B | partial |
| `mochi_dram_8x407040x128` | gx = 4, W = 1, h = 32, T = 32, cpi = 2 | 16 / 199 | 0.92 | 1 370 624 B | 1 393 056 B | 22 432 B | partial |
| `mochi_dram_28x6360x768` | gx = 8, W = 3, h = 10, T = 30, cpi = 1 | 17 / 20 | 0.15 | 1 383 168 B | 1 393 056 B | 9 888 B | partial |
| `xtts_l1_505x1024` (L1 in → L1 out) | gx = 32, W = 1, h = 4, T = 4, cpi = 2 | 2 / 2 | 0 | 100 864 B | 1 360 288 B | 1 259 424 B | `dram_resident` |
| `xtts_l1_1024x1024` (L1 in → L1 out) | gx = 32, W = 1, h = 8, T = 8, cpi = 2 | 2 / 2 | 0 | 141 824 B | 1 327 520 B | 1 185 696 B | `dram_resident` |

What differs from BH: with `P` = 64 each core holds 110/64 = 1.7× the rows, so on WH the partial-resident DRAM cases
solve to the coarsest chunk at `W` = 1 (`gx` = `Wt`, `T` = 32) with `K` = 16 resident chunks — the same 1 MB residency
the budget allows on BH — and `ρ` rises (`vae_dram_262144x256`: 0.16 → 0.5; `vae_dram_1048576x128`: 0.58 → 0.75).
The sharded cases are fully resident on both. No block knob is pinned to a minimum: every WH plan is at the coarsest
chunk the WH budget fits.

## Data-movement budget

`X` is the input bytes. `ρ = Σ_cores (B−K)·T / Σ_cores B·T` is the non-resident fraction (0 in `dram_resident`). `P_used = U·cpi`, or `P` when `U ≥ P`.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | `1 + ρ` (block-sharded: **0** — the shard is consumed in place; L1 interleaved input, R11: **0** — the same `1 + ρ` reads come over the NoC from the L1 banks) | The tail residency keeps `K = min(B, K_max)` chunks per core in L1 across the combine. Only the `B−K` head chunks are re-read in pass 2. With Float32 input (R4) `X` doubles and `K_max` about halves, so `ρ` grows: for `vae_dram_65536x512`, `ρ` goes from 0 to 0.5. TILE γ/β adds `2·W` 64 B row-0 reads per tensor per block, replacing the one RM slice read. R1's pilot adds `2·W·64 B` per core (TILE: rows 0–1 of faces 0/1 of the slice's first tile row; RM: one stick segment) — read in chunk 0's barrier. R5 (`HW % 32 ≠ 0`): RM reads only an image's `HW` sticks, so each image's last tile row is short by `32 − HW % 32`. TILE reads the whole padded tile row, whose pad bytes are part of the tensor's DRAM pages. R6 (`C % 32 ≠ 0`): a row's last column slice reads only `ceil(vc_last/32)` tiles per tile row (TILE), or the stick's `vc_last·in_elem` valid bytes (RM). Both are exactly the input's own pages. The partial slice's γ/β reads are `align_up(vc_last·aff_elem, 64)` B (RM). That read stays inside the γ/β tensor's aligned DRAM page. On TILE they are the faces-0/1 row-0 runs of `ceil(vc_last/32)` tiles. Input crossings stay `1 + ρ`. R7 (bfloat8_b): an input tile is 1 088 B (0.53× bf16), and the larger `K_max` lowers `ρ` (`vae_dram_262144x256`: 0.16 → 0). The pilot and bfloat8_b γ/β add one 64 B exponent-section read per tile, `3·W` 64 B reads instead of `2·W`. | block-sharded: the pilot comes over the NoC from the band's first core row (logical; R12: a COL_MAJOR grid's band-first cores are a physical column, an HS unit's pilot is its root's own shard), from the column holding each group's first channel (R3): TILE 16 B per group lane, RM one 16 B-aligned span of stick 0 per source column (`≤ 2P + 16` B; the unit root reads every lane, other cores their own). RM staged rows (R3): core-local NoC copies, `≤ 32k·2P` B per staged row in and its valid sticks back out — no DRAM, no other core. R5 k-fill (DRAM `hw_non_aligned`): core-local NoC writes into the pass-1 copy of an image's last tile row, once per block whose chunk holds it. RM writes `32 − HW%32` sticks of `P·in_elem` B; TILE writes `2·W·(32 − HW%32)` face rows of `16·in_elem` B. No DRAM, no other core. For bfloat8_b input each face row is 16 mantissa bytes; its shared-exponent byte is a reader store (R7). |
| output | 1 (block-sharded: **0** — packed / untilized straight into the output shard; in place that shard is the input's, so no second L1 buffer either; L1 interleaved output, R11: **0** — written once over the NoC into the L1 banks) | Written once, in pass 2 | L1 interleaved output (R11): `X` over the NoC to the L1 banks, in place of the DRAM write |
| gamma | `P_used·W·64 B` total (each core reads its own slice once per block) | Reuse-shared across a unit's `cpi` cores, read per core (`affine_mcast` deferred) | 0 |
| beta | same as gamma | same | 0 |
| per-channel / per-group partials | 0 (never leave L1) | Collapsed on-core to 2 × 32 lanes before the combine | gather: `P_used × gr × 256 B` (4 × `gr`·64 B writes: an exact plan's hi + lo rows go as one 128 B write per face) + `P_used` semaphore incs; block-sharded R3: one row pair per image segment of each core (`Σ NSEG_core × 256 B`), into the image's slot block of the unit root (whole-width units: a 2-D fan-in from `gx × band rows` cores) |
| group stats | 0 | — | mcast: `U × 8 KB` sent, delivered to `cpi` cores per unit; block-sharded R3: `U × NU × 8 KB`, delivered to the unit rectangle (a column, or the whole grid width × band rows) |

**Totals per tier:**

| Tier | Bytes |
|------|-------|
| DRAM | `X·(2 + ρ) + 2·P_used·W·64 B` |
| Cross-core NoC | `P_used·gr·256 B + U·8 KB` (multicast) |
| Core-local re-reads | pass 2 reads the resident `K·T` tiles from L1 (≈ `X·(1−ρ)`) |

Wormhole (Refinement 20): the crossings formulas are unchanged; `P_used ≤ 64` and `ρ` per case is in the Wormhole
section's plan table (the partial-resident DRAM cases re-read 0.5–0.92 of `X` in pass 2 on WH).

> Cheapest-traffic split considered: `n × xs × ht` row split with every chunk resident (input crosses DRAM once) — delta vs. the implemented split: 0 whenever `B_max ≤ K_max` (`dram_resident`); otherwise `ρ·X` DRAM bytes, which no split can remove because every core already holds a slice and `X` exceeds the aggregate free L1 `P·K_max·T·2 KB`. Implemented: the same `n × xs × ht` split with tail residency `K = min(B, K_max)`. Not deferred — the implemented split **is** the cheapest; the partial-resident tail is the maximum residency the L1 allows, and the variable-`cpi` lamp is the only remaining lever (occupancy, not traffic).
