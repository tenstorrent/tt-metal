# data_movement kernel keys

`data_movement.py` exposes `OPS`, `kernel_key(record)` and `shrink(record)`. Running
`python3 data_movement.py` runs the self-check (more than 6 example records per op group).

This is a static model of the **Quasar** selection on this branch. The C++ ops were read but not built or run. Paths below are relative to `ttnn/cpp/ttnn/operations/`. In the tables, `R` = `data_movement/reshape_view/reshape.cpp` and `QX` = `experimental/quasar/`.

## Key rules

- **First element:** the predicted device program factory. Host-side lowerings are chained with `>`: for example, an unaligned TILE slice is `[untilize…]>SliceRm>[tilize…]`.
- **Metadata-only calls** give `NO_DEVICE_OP`. A call that TT_FATALs gives `FATAL`. An `expr` value anywhere in the record gives `UNRESOLVED`. In those cases `shrink` returns the record with its shapes unchanged.
- **What stays in the key:** a property stays only if it changes one of three things:
  - the factory;
  - a kernel source file;
  - a compile-time define or code-selecting boolean CTA.

  Each one kept is cited in the tables below.
- **What is dropped:** padding amounts, partial last shard or core, block and loop counts, and interleaved DRAM vs L1 (TensorAccessor args only). So 320x320, 640x320 and 320x640 tilize (or untilize) collapse to one key; the self-check asserts this.
- **Memory descriptor in keys:** `I` for interleaved, or `HS-L1`, `WS-DRAM` and so on for sharded tensors. Sharded L1 vs DRAM does pick factories and validations: reshard, s2i, and the i2s writer.
- **Grid size:** the wide-row and Quasar batched-slice thresholds are evaluated on the 8x4 tt-sim grid (`GRID=32`). On the 2-node emulator these thresholds move. Re-key with `GRID_X, GRID_Y = 2, 1` for that grid.
- **Dtype:** the key contains only code-path flags derived from the dtype, never the dtype itself:
  - fp32 dest accumulate, i.e. `fp32acc` vs `bf16acc` (tilize: TWVP default factory :33, tilize block factory :49; untilize: `untilize.cpp:70`);
  - `int32` (Quasar 32-bit dest plus UnpackToDest, tilize default :234-241);
  - `dtype_chg`, which adds a compute kernel (i2s :333, s2i :222, copy, clone);
  - block-float `typecast>` detours (reshape, permute, transpose, pad).

## Block-float on Quasar (shrink)

Quasar has no BFLOAT8_B or BFLOAT4_B. `shrink` never keeps them.

- **Becomes MXFP8_E4M3:** TILE tensors and `dtype` args (for example `to_layout(..., dtype)`), when MX keeps the key.
  - It is also MX when MX and BFLOAT16 land on the same path and only a bfp-specific path is lost. Example: fp32 dest for a BFLOAT8_B tilize output. MX output does not set fp32 acc.
- **Becomes BFLOAT16:** in every other case. This includes ROW_MAJOR tensors and any op that rejects MX:
  - base reshape when data moves (validate lacks MX; `QX/reshape_view/reshape.cpp:386`, `device/reshape_device_operation.cpp:27`);
  - slice when `rm_only` (`QX/slice/slice.cpp:410`);
  - base pad (validate), and `QX/pad` except when interleaved, value 0 and tile-aligned (`QX/pad/pad.cpp:431-446`);
  - the quasar transpose for anything other than CN (`QX/transpose/transpose.cpp:460`);
  - sharded permute or transpose (`permute.cpp:82-99`);
  - upsample (`QX/upsample/upsample.cpp:93`);
  - fold (`QX/fold/fold.cpp:419`).
- **When the dtype change alters the key:** the bfp-only path, e.g. `typecast>ReshapeViewTiled>typecast` or `typecast>PadTileMulticore`, is unreachable on Quasar. In that case `shrink` sets `key_changed_by_dtype=True` and appends `bfp-only path unreachable on Quasar: key A -> B` to the notes. The self-check allows a key mismatch only then.
- **MX that does not change the key:** permute and transpose detour MX through bf16 in DRAM except for CN (`permute.cpp:82-99`, `transpose.cpp:363-375`). untilize of MX gives BF16 (`common/common.hpp:355`). Tilize to MX needs a bf16 or fp32 input (`QX/tilize/device/tilize_device_operation.cpp:151`).

## Selection tables

### Reshape and view
| call | key[0] | decided by |
|---|---|---|
| reshape: same shape, padded shape and memory config | NO_DEVICE_OP | R:674-680 |
| reshape: same shape, different memory config | `to_memory_config` (→ tables below) | R:718-724 |
| reshape: last dim kept, same sharded-ness and buffer, and (RM, or `[-2]` unchanged, or both `[-2]` %32) | NO_DEVICE_OP (`PerformView`) | R:798-809 |
| reshape RM (data moves) | `ReshapeViewRM` (+ `s2i>`/`>i2s` when sharded, R:249-271) | `device/reshape_device_operation.cpp:13-19` |
| reshape TILE (data moves) | `ReshapeViewTiled` (bfp: `typecast>…>fill_pad>typecast`, R:540-596) | same |
| ND-sharded | `ND_SHARDED_RESHAPE` (DRAM round-trip, not modelled) | R:741-793 |
| view, experimental.view, alias_view | NO_DEVICE_OP | `view/view.cpp:12-48`, `experimental/reshape/view.cpp:16-119` |
| squeeze / unsqueeze / unsqueeze_to_4D | reshape rules on the resulting shape | `squeeze.cpp:66`, `unsqueeze.cpp:10-45`, `core/core.cpp:20-30` |

RM key flags:
- `src16`/`src64` are the bool CTAs `src_aligned_to_16/64` (`reshape_rm_program_factory.cpp:197-198`).
- `2kernels`: a second writer kernel exists when the pages divide each other AND (the destination page %16 == 0 OR the output is not in DRAM) (:97-98).

Codegen reshape (`reshape_codegen`) is WH/BH-only (`common/common.cpp:1400-1407`), so it never runs on Quasar.

`QX reshape` is the same selection. It has a single reader/writer pair, and MX is FATAL when data moves. The base tiled factory can use 1-3 reader/writer pairs on Quasar (`reshape_tiled_program_factory.cpp:349-392`). That count is numeric and in the program hash, but it is not modelled; small shapes give 1 pair.

### to_layout (`core/to_layout/to_layout_op.cpp`, same in QX)
| from → to | condition | lowers to |
|---|---|---|
| same layout | | NO_DEVICE_OP (:65-84) |
| TILE → RM | tile-aligned | `untilize` (:135) |
| TILE → RM | padded | `untilize_with_unpadding` (:184) |
| RM → TILE | aligned | `tilize` (:161) |
| RM → TILE | unaligned, HEIGHT_SHARDED | `pad>tilize` (:188-205) |
| RM → TILE | unaligned, otherwise | `tilize_with_val_padding` (:225) |

### tilize (picker at `tilize/device/tilize_device_operation.cpp:375-456`)
Checked top to bottom:
1. `use_multicore=False` or sub-grid → SingleCore.
2. Sharded input → MultiCoreSharded when all of these hold (:56-167):
   - L1 in and out;
   - shard dims %32;
   - HS input → I or HS output; WS/BS input → same layout out.

   Otherwise → Default.
3. **Wide rule → `TilizeMultiCoreBlock`** (:442-453) when all of these hold:
   - tiles_per_row > 32;
   - tiles_per_col > 32 OR tiles_per_row > tiles_per_col (per batch);
   - Default would use fewer cores, i.e. batch·tpc < grid.
4. Otherwise Default.

Not modelled: `!enough_space_height` → Block (live-L1 dependent), and BH UINT8 → Block.

`QX tilize` never picks Block (Gen2 DM self-loop, :235-239, :268-270). It uses Default for wide inputs, SingleCore when L1 runs out, and `TilizeWidthSharded` for WS.

### tilize_with_val_padding / tilize_with_zero_padding
Picker at `tilize_with_val_padding/device/…operation.cpp:46-101`:
- TILE input → NO_DEVICE_OP (:129).
- Sharded → `Sharded` only when all of these hold (:19-43), else Default:
  - WIDTH_SHARDED;
  - L1 in and out;
  - same layout;
  - equal non-height dims.
- `!use_multicore` → SingleCore.
- **Quasar guard:** tiles_per_row > 128 with sub-blocks < grid → BlockInterleaved (:77-90).
- Wide rule (above) → BlockInterleaved.
- Otherwise Default.

The QX copy has only SingleCore and Default (`QX/tilize_with_val_padding/.../operation.cpp:45-90`). Padding amounts are runtime-only (no define).

### untilize (`untilize/untilize.cpp`, picker `untilize/device/untilize_device_operation.cpp:353-445`)
- Codegen is skipped on Quasar (:228-229).
- A padded, non-sharded input → `untilize_with_unpadding` (:58-66).
- Then, in order:
  1. SingleCore / SubCoreGrids.
  2. L1-sharded with an identical spec → ShardSpecIdentical. NDIdentical is not used on Quasar (:397); the QX copy still uses it.
  3. Interleaved in and out with the wide rule (tiles_per_col = total height) → `UntilizeBlock` (:419-428).
  4. ND input → NDShardInput.
  5. Otherwise MultiCore.

Not modelled: the ParallelizeColumn and SingleCore fallbacks for rows too wide for L1 (`get_pf_type` :51, live-L1).

### untilize_with_unpadding (picker `…/untilize_with_unpadding_device_operation.cpp:80-135`)
In order:
1. Sharded input → Sharded / NDSharded.
2. Sharded output → MultiCoreInterleaved (:98-100). The QX copy lacks this override.
3. SingleCore.
4. Wide rule → BlockInterleaved.
5. Otherwise MultiCoreInterleaved.

### to_memory_config (`core/to_memory_config/to_memory_config_op.cpp:262-372`, QX same → `prim::qsr`)
| in → out | key[0] |
|---|---|
| same config, no dtype | NO_DEVICE_OP (:271-274) |
| BLOCK_SHARDED DRAM on either side | FATAL (:281-287) |
| sharded → sharded, RM with different widths and different layouts | `ShardedToInterleaved>InterleavedToSharded` (:297-311, :329-346) |
| sharded → sharded with dtype | `CopyDefault*` (:313-319) |
| sharded → sharded | `reshard` + reshard factory (:320-322) |
| interleaved → sharded | `InterleavedToSharded` (:349-361) |
| L1 legacy-sharded → interleaved | `ShardedToInterleaved` (:364-366) |
| everything else | `CopyDefaultRowMajor` / `CopyDefaultTilized` (:368-372; `copy_device_operation.cpp:66-75`) |

### reshard (`reshard/device/reshard_device_operation.cpp:54-122`)
| condition | factory |
|---|---|
| HS→HS | `SameWidth<L1 \| DRAM>` (by output buffer) |
| RM WS→WS, output L1, cores·shard_w > W | `Generic(padW)` |
| RM WS→WS, output L1, otherwise | `SameHeight<L1>` |
| RM WS→WS, output not L1 | `SameHeight<DRAM>` |
| other legacy, no DRAM | `Generic`, with `(diffwidth)` when the shard widths differ (`reshard_reader_diff_width`, `reshard_program_factory_generic.cpp:698`) |
| DRAM→DRAM | `NdReshardCopyPages` (whole grid) |
| other ND/DRAM cases | `NdCopyLocal<in \| out>` |

`QX reshard` picks Generic even when DRAM is involved, and its padW test uses the 1-D grid extent.

### Copies
- **copy / assign:** same memory config → `CopySameMemoryConfig`, else DefaultRowMajor / DefaultTilized (`copy/device/copy_device_operation.cpp:66-75`).
- **clone:** a single `CloneProgramFactory`. Inside it, `shards_in_l1` selects the sharded kernels (`clone_program_factory.cpp:41`). Mixing sharded and interleaved is FATAL.
- **move / reallocate** (`core/core.cpp:61-64` → `move/move.cpp:225-231`):
  - sharded → `MoveSharded`;
  - interleaved → `MoveMultiCore`, which reuses CopySameMemoryConfig with BACKWARDS (`copy_same_memory_config_program_factory.cpp:137`).

  Overlap vs BANK_SPLIT depends on live allocator state and is not modelled. `QX move` has no BANK_SPLIT; its overlapping moves run on 1 core (`QX/move/device/move_device_operation.cpp:141`).

### Slicing (`slice/slice.cpp`, `slice/device/slice_device_operation.cpp:426-460`)
- **Full slice** with the same memory config → NO_DEVICE_OP (L211).
- **`rm_only`** is true when any of these hold (L237-248): not TILE; step != 1; rank 1; `begins[-1] % 32`; `begins[-2] % 32`. A TILE `rm_only` slice runs `untilize>SliceRm*>tilize*`. The inner untilize and tilize factories are part of the key (L427-429, L198-207).
- **RM factories:**
  - `SliceRmSharded`: HS in and out, no step, aligned begin;
  - `SliceRmStride4d` / `SliceRmStrideNd`: rank ≤4 or not (kernel file, `slice_program_factory_rm_stride.cpp:47-56`);
  - `SliceRm` otherwise. Begin misalignment is only a runtime fixup.
- **TILE:** `SliceTile`. Its `(qsr_batched)` variant uses separate batched reader/writer files on Quasar only, when the busiest core has ≥8 tiles (`slice_program_factory_tile.cpp:27-48`).
- **Composite `via_L1_interleaved`:** L388-424.
- **`__getitem__`** → `ttnn.slice` (`ttnn/ttnn/operations/core.py:163`).
- **narrow** → NO_DEVICE_OP (sub-buffer view, `narrow/narrow.cpp`).
- **chunk** → slices.
- **split** → `SplitTiled` when `can_use_tile_kernel` holds (`split/split.cpp:366-379`), otherwise one slice per chunk. `SplitTiled` needs ≥2 tiles in H and W, z ≤ 8, chunks ≤ 4, and W%32 == 0. Its 2-chunk path is `two_chunks`.
- **slice_write** (`experimental/slice_write`, device op L16-38):
  - sharded RM → RMShardedInput;
  - sharded TILE → TiledShardedInput;
  - otherwise `to_RM>RMInterleaved`, plus RMInterleaved for TILE.

### concat (`concat/concat.cpp`, `device/…:37-100`)
Codegen and `ConcatTiledUnaligned` are off on Quasar (`common.cpp:1400`, tiled_unaligned :80).

- **TILE with a padded concat dim** (non-last input) or rank 1 → `untilize_with_unpadding>Concat>tilize_with_val_padding` (L96-143).
- **RM last-dim concat with byte-misaligned widths** → `transpose>Concat>transpose` (L189-219).
- **Interleaved or DRAM-sharded** → `ConcatProgramFactory`, with the `WIDTH_CONCAT` define for an RM width concat (`concat_program_factory.cpp:227`).
- **L1 zero-copy:**
  - interleaved output → `ConcatS2I`;
  - BS → `ConcatBlockSharded`;
  - 2-input width concat → `ConcatS2SRM` / `ConcatS2STiled`;
  - otherwise `ConcatS2SMulti`.
- The default output is DRAM interleaved (L432-433).

### pad (`pad/pad.cpp`, `pad/device/…:76-118`)
- **Zero padding** → NO_DEVICE_OP (L675-679).
- **TILE:**
  - Front padding → FATAL.
  - `FillPad>` when the input has implicit tile padding (`fill_pad/fill_pad.cpp:16-28`).
  - No new tiles → `FillPad(view)` / NO_DEVICE_OP (L613-614).
  - Otherwise `PadTileMulticore` / `PadTileCore` (`use_multicore`).
  - BFP8 → `typecast>`.
- **RM:**
  - sharded HS L1→L1 → `PadRmShardedWidthOnly` / `PadRmShardedHeightOnly`;
  - other cases → `PadRmReaderWriterMultiCoreDefault`, or `PadRmReaderWriter` for single-core.
  - The `PAD_ALIGN_DFB` define is set for front padding or a stick that is not DRAM-aligned (L121-147). DRAM alignment is assumed to be 32 B.
- Pad codegen is WH/BH-only.

### permute / transpose
**permute** (`permute/permute.cpp`, `device/permute_device_operation.cpp:27-51`):
- NO_DEVICE_OP for the identity, or when only size-1 dims move (:189-229).
- 4D interleaved {0,1,3,2}/{0,2,1,3}/{1,0,2,3} → `transpose_WH/HC/CN` (:172-182).
- RM, last dim kept → `PermuteMultiCoreRowInvariant`; last dim moved → `BlockedGeneric`.
- TILE:
  - last two dims kept or swapped → `TileInvariant`;
  - one tile dim moved → `TileRowInvariant`;
  - both moved → `TiledGeneric`. On Quasar it bounces through the scratchpad (:731); numeric.
- bfp is typecast unless WH/CN/CNWH (:119-129).

**transpose** (`transpose/transpose.cpp`, device op :304-377):
- NO_DEVICE_OP when the dims are equal or both have padded size 1 (:389-399).
- NH/NW/CW → permute (:225-233).
- Interleaved RM WH/HC/CN → `prim::permute` (:218-241).
- WH: `TransposeWHShardedRM` / `TransposeWHSharded` / `TransposeWH`.
- HC: `TransposeHCSharded` / `TransposeHCRM` / `TransposeHCTiledInterleaved`. `padC` keys the `NEEDS_PADDING` define and the padding-aware kernels (`transpose_hc_tiled_interleaved_program_factory.cpp:174-211`).
- CN: `TransposeCN`, with the `CN_RM` define for RM.

### repeat / expand / repeat_interleave
- **repeat** (`repeat/repeat.cpp`; codegen is WH/BH-only):
  - all counts 1 → to_memory_config;
  - a count of 0 → zeros;
  - TILE with aligned H and W → `RepeatHigherDim(tile)`, one launch per dim (:580);
  - otherwise RM `RepeatHigherDim(rm)` and/or `RepeatLastDim` (:608-612). TILE input is wrapped in untilize/tilize.
- **expand** → repeat (`expand/expand.cpp:66`).
- **repeat_interleave:** native on Quasar:
  - last dim → transpose chain (:130-140);
  - otherwise `to_RM>unsqueeze>Concat>reshape` (:154-183);
  - sharded L1 RM 4D → upsample nearest (:77-99).

### embedding (`embedding/embedding.cpp`, device op :34-46)
- TILE indices → `EmbeddingsTilizedIndices`.
- Index width %32, hidden %32 and TILE output → `EmbeddingsFused`, plus the `OUT_SELF_LOOP` define when the output is sharded.
- Otherwise `EmbeddingsRM` (→ `to_layout_TILE` when TILE output was requested).
- A TILE weight is untilized first (:42-48).
- Defines: GENERIC / PADDED (`pad_token`) and UINT32 / BF16 indices (`embeddings_fused_program_factory.cpp:297-300`).
- Not modelled: `EmbeddingsFusedRuntimeRows` (`runtime_rows`, always the full grid).

### upsample / fold
- **upsample** (`pool/upsample/device/upsample_device_operation.cpp:25-42`):
  - bilinear → `auto_HS>halo>UpsampleBilinear`;
  - integer nearest → `UpsampleMultiCoreSharded` / `UpsampleMultiCoreInterleaved`;
  - float scale, or WS RM → `UpsampleNearestFloat`.
- **quasar.fold** (`QX/fold/fold.cpp`, `device/fold_device_op.cpp:17-23`):
  - `use_transpose_as_fold` → `pad>transpose>reshape` chain;
  - sharded L1 or NHWC input → `i2s>halo>FoldMultiCore`;
  - otherwise `pad>FoldMultiCoreDRAM`.

## Shrink

- **Method:** candidate small shapes are generated per op and re-keyed. The first candidate that keeps the key and fits 8x4 wins.
- **Shape classes:** tile dims go to 32, or to n%32 when unaligned. Leading dims go to 1 or 2. Slice, pad and narrow offsets keep their 32-alignment and residue.
- **Shard grids** are rebuilt from (0,0) on at most 2 cores, with orientation and type kept.
- `outs` is cleared because it must be recomputed.
- If nothing fits, the record is returned unchanged with a `shrink: cannot fit 8x4` note.

## Cases needing more than 2 cores, and other limits

- **Wide-row Block factories** (tilize Block, TWVP BlockInterleaved, untilize Block, UWU BlockInterleaved): these need more than 32 tiles per row, so the shrunk case is a 32x1056 row. The Block 2D split then usually takes more than 2 cores. The cutoff also depends on the grid: on the 2-core emulator, Default fills the grid at 2 tile-rows and Block is chosen far less often. The known Quasar wide-short tilize Block issue (Gen1 picker, from_torch(TILE) FATAL) lives here. The QX tilize never picks Block.
- **Quasar TWVP guard Block** (>128 tiles per row) shrinks to 129 tiles wide.
- **`SliceTile(qsr_batched)`** (≥225 output tiles on the 32-core grid) and splits/chunks that lower to it use 32 cores at 8 tiles each, e.g. [1,1,8192,32]. On a 2-core grid 16 tiles would be enough.
- **TILE `rm_only` slices whose inner tilize is BlockInterleaved** keep a tall/wide input (e.g. [1,1,2112,1056]).
- **Full-grid factories regardless of shape:** `NdReshardCopyPages`, `EmbeddingsFusedRuntimeRows`, RM `FoldMultiCoreDRAM`, and the RM reshape/repeat kernels, where idle cores run `nop`.
- **`SplitTiled`** needs at least num_chunks cores.
- **Not modelled:**
  - live-L1 decisions (`enough_space_height` → Block or SingleCore; untilize ParallelizeColumn);
  - move overlap / BANK_SPLIT;
  - the base reshape tiled reader/writer pair count;
  - Quasar tilize-default reader thread count and batched writer;
  - ND-sharded reshape;
  - the `slice_write` and `alias_view` geometry (alias_view is never shrunk);
  - `i2s` (grid, shard_shape) overload details.

## Shrink notes (size pass)

- `ttnn.embedding`: weight may be passed as `weight=` kwarg; vocab is runtime-only (the runner draws ids in
  `[0, weight rows)`), so the table shrinks to `[64, hidden tile-class]`.
- `ttnn.slice` with device-tensor `starts`/`ends` (`SliceTileTensorArgs`): the runner binds starts=0 / ends=input
  extent; only the input shrinks, keeping `shape[slice_dim] = num_devices * (tile-class size)` (validate:
  divisible by `num_devices`, tile-aligned output on TILE dims).
- `ttnn.experimental.slice_write` with symbolic `begins`/`ends` strings: the runner writes at begins 0 / ends
  input.shape, so input and output shrink together (output kept taller than the written segment).
- Placeholder-string shard specs (e.g. `"nlp_create_qkv_heads_decode default"`) are derived by the runner from the
  recorded shape: shapes are kept, and the core-count / fit helpers skip them.
- `ttnn.to_layout` BFLOAT8_B tilize (`fp32acc` -> `bf16acc`) is a bfp-only path (`key_changed_by_dtype`), not a
  shrink mismatch.
