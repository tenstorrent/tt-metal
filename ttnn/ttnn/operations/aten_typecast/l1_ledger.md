# L1 Ledger: aten_typecast

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes from `op_design.md` → Blocking Model:
`tile` (the flattened tile axis, extent knob `block_tiles`), `batch`, `tile_row` and `tile_col` (all three folded into
`tile`), and `element` (the 32×32 contents of one tile, atomic). Compute config: `fp32_dest_acc_en = True`.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `cb_depth_blocks * block_tiles` | `cb_depth_blocks * block_tiles` at peak: compute holds block *b* (waited `Upfront`, popped `AtEnd`) while the reader fills block *b+1*. At every golden / Qwen3 shape `cb_depth_blocks = 1`, so the live set is one block | `{tile: spans → block_tiles × cb_depth_blocks, batch: folded into tile, tile_row: folded into tile, tile_col: folded into tile, element: spans → whole tile (one page = 32×32)}` | holder(src) = `x.dtype`: Float32 / Float16_b / Int32. This is the DRAM input ABI, upstream of DEST: the Float16_b page under fp32 DEST truncates nothing (the unpack widens exactly). Float32 / Int32 are unpacked straight to DEST (`UnpackToDestFp32`) | reader | compute | whole kernel, streaming, one block per handshake | **cannot share with `cb_output_tiles`**: the lifetimes are concurrent (compute reads block *b* here while packing block *b* there), and the page formats differ (and so do the sizes for float32 ↔ bfloat16). **Cannot transform in place**: the output format differs from the input format in every converting recipe, and the writer would become a second consumer of this CB (CB ownership rule). No other CB exists to alias |
| `cb_output_tiles` | `cb_depth_blocks * block_tiles` | `cb_depth_blocks * block_tiles` at peak: the writer drains block *b* while compute packs block *b+1*; one block at every target shape | `{tile: spans → block_tiles × cb_depth_blocks, batch: folded into tile, tile_row: folded into tile, tile_col: folded into tile, element: spans → whole tile (one page = 32×32)}` | holder(dst) = `out.dtype`: Float32 / Float16_b / Int32. This is the DRAM output ABI. A Float16_b page under fp32 DEST loses nothing: every recipe makes its value bf16-exact in DEST before the pack (`rne_bf16` masks the low 16 bits; `copy` of a bf16 value, `e4m3`, `nonzero_*` are exact) | compute | writer | whole kernel, streaming | **cannot share with `cb_input_tiles`**: concurrent lifetime, different page format. **No pack-into-destination saving is available**: this CB *is* the destination; compute packs straight into it, with no scratch CB between unpack and pack (every recipe stage runs in DEST) |

**Capacity vs. live set.** At `cb_depth_blocks = 2` the second block is the double-buffer slot (a pipelining
decision, `BUFFER_DEPTH_BLOCKS`). It exists only when a core owns ≥ 2 blocks, because
`cb_depth_blocks = min(BUFFER_DEPTH_BLOCKS, num_blocks_per_core)`. So capacity equals the live set in every case: no
CB is sized to a block whose live set is one tile. The reader writes and pushes whole blocks, and compute's chain waits
for and pops whole blocks.

## Symbol table

| Symbol | Bound | Predicate / source establishing it |
|--------|-------|------------------------------------|
| `block_tiles` | `1 ≤ block_tiles ≤ BLOCK_TILES_CAP = 32` | `block_tiles = ceil(tiles_per_core / ceil(tiles_per_core / BLOCK_TILES_CAP))` |
| `cb_depth_blocks` | `1 ≤ cb_depth_blocks ≤ BUFFER_DEPTH_BLOCKS = 2` | `min(BUFFER_DEPTH_BLOCKS, num_blocks_per_core)` |
| `in_page` | ∈ {2048, 4096} B | `x.buffer_page_size()`; holder(src) ∈ {BFLOAT16, FLOAT32, INT32}, 32×32 tiles |
| `out_page` | ∈ {2048, 4096} B | `out.buffer_page_size()`; holder(dst) ∈ {BFLOAT16, FLOAT32, INT32} |
| `tiles_per_core`, `num_tiles` | unbounded op dimensions; **appear in no capacity expression** | they set `block_tiles` and `num_blocks_per_core` only through the clamp above |

## Total per-core footprint

```
L1(CBs) = cb_depth_blocks * block_tiles * (in_page + out_page)
        ≤ 2 * 32 * (4096 + 4096) = 524,288 B  (512 KiB, worst case: float32/int32 in and out, multi-block cores)
```

| Term | Scales with |
|------|-------------|
| `block_tiles` | `BLOCK_TILES_CAP` (and `tiles_per_core`, i.e. `MIN_TILES_PER_CORE` and the tensor size, below the cap) |
| `cb_depth_blocks` | `BUFFER_DEPTH_BLOCKS` (only when a core owns ≥ 2 blocks) |
| `in_page + out_page` | the `(src, dst)` holders: 4 KiB (bf16 ↔ bf16), 6 KiB (f32 ↔ bf16), 8 KiB (f32 / int32 ↔ f32 / int32) |

At the target shapes: `(1, 128, 3072)` bfloat16 → float32 is `1 * 4 * (2048 + 4096) = 24 KiB`, and `(1, 128, 1024)` float32 →
bfloat16 is `1 * 2 * 6144 = 12 KiB`.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x` | 1 | Each tile is read once, by the one core that owns it. There is no second pass (every recipe stage runs in DEST between one unpack and one pack) and no shared operand, so nothing is re-read | 0 |
| `out` | 1 | each tile is packed once and written once by the same core | 0 |

**Totals per tier:**
- DRAM: `num_tiles * (in_page + out_page)` bytes. That is 2,359,296 B for `(1, 128, 3072)` bfloat16 → float32 and 786,432 B for `(1, 128, 1024)` float32 → bfloat16, the user's 2.36 MB and 0.79 MB speed-of-light figures.
- Cross-core NoC: 0.
- Core-local: each tile is unpacked once and packed once.

> Cheapest-traffic split considered: contiguous ranges of the flattened `tile` axis. Round-robin tiles and 2-D
> rectangles tie with it, since every split of an elementwise op moves exactly R + W. The only higher-traffic option,
> the torch-tt multi-dispatch composition, moves k·(R + W) with k ≤ 5 and is a `rejected` regime. Implemented:
> contiguous ranges of the flattened `tile` axis, which **is** the cheapest-traffic split. Nothing is deferred on
> traffic grounds.
