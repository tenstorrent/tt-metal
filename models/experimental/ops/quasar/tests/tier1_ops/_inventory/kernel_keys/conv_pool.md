# conv_pool kernel keys

`conv_pool.py` exposes `OPS`, `kernel_key(record)` and `shrink(record)`. Run `python3 conv_pool.py` for the
self-check: 23 hand-built records (resnet50, z_image_turbo, tt_dit VAE, whisper conv1d, pools, fold, conv3d,
mesh halo) plus duplicate-collapse asserts. Over the 200 real conv/pool records in `../extract/*.json` there are
42 distinct keys and 0 shrink mismatches.

This is a static model. The C++ was read but not built or run. Paths are relative to `ttnn/cpp/ttnn/operations/`,
and `QX` = `experimental/quasar/`.

Ops covered:
- `ttnn.conv2d` / `ttnn.experimental.quasar.conv2d`
- `ttnn.conv1d` / `quasar.conv1d`
- `ttnn.max_pool2d` / `ttnn.avg_pool2d` / `quasar.max_pool2d` / `quasar.avg_pool2d`
- `ttnn.space_to_depth`
- `ttnn.experimental.conv3d` / `quasar.conv3d`
- `ttnn.experimental.prepare_conv3d_weights`
- `ttnn.prepare_conv_weights` / `ttnn.prepare_conv_bias`
- `ttnn.experimental.neighbor_pad_halo` and `ttnn.experimental.halo_scatter` (added on request)

## Quasar routing (why every key is a `qsr::` key)

The mainline conv, pool, halo and fold factories build legacy `KernelDescriptor` / `CreateKernel` kernels. Example:
`conv/conv2d/device/conv2d_op_sharded_program_factory.cpp:1174-1221`. On Quasar those kernels throw
`ComputeKernel is not supported on Quasar` (`tt_metal/impl/kernels/kernel.hpp:673,880`). The Quasar-ported
versions are the `QX` forks, which use Metal-2 `ProgramSpec` and `*_metal2.cpp` kernels:
- `QX/conv2d/device/conv2d_op_sharded_program_factory.cpp:1659-1690`
- `QX/pool_generic`, `QX/halo`, `QX/fold`, `QX/conv3d`

Therefore `ttnn.X` records are keyed exactly like `ttnn.experimental.quasar.X`, so the test must call the `QX` op.

`neighbor_pad_halo` and `halo_scatter` have **no** Quasar fork. Their factories are legacy `CreateKernel`:
- `experimental/ccl/neighbor_pad_halo/device/neighbor_pad_halo_program_factory.cpp:413,1317`
- `.../halo_scatter_program_factory.cpp:103`

On Quasar they would FATAL today. They are keyed for completeness.

## Key shape

`(main_factory, (composite stages ...), code-path flags ..., path)`

- **Stages** are the device programs the composite launches, in order. Examples:
  - `i2s(DRAM)`, `reshard`, `reshard(if_not_optimal)`, `tilize`, `to_layout(RM)`, `padded_slice(RM)`;
  - `halo[RM|TILE, HS|BS|WS, pad|nopad(, cfg_dram)]`;
  - the conv or matmul factory;
  - `untilize`, `slice_write`, `s2i(DRAM)`.
- **Path** is `L1`, `DRAM:single` (auto/explicit one slice → `run_L1_op` + `to_memory_config(DRAM)`) or `DRAM:sliced`.
- **Dropped from the key:** shapes, core counts, block sizes and `act_block_h_override`. Also dropped:
  - `enable_act_double_buffer` / `enable_weights_double_buffer`, which only change CB page counts (`QX/conv2d/device/conv2d_op_sharded_program_factory.cpp:1259-1275`; `conv/conv2d/conv2d_op_program_factory_common.cpp:209-258`);
  - `deallocate_activation` and `reallocate_halo_output` (`move` only);
  - the slice type (height vs width only changes slice geometry, `QX/op_slicing/op_slicing.cpp:24-40`);
  - dtype, except fp32 dest-acc.

## conv2d / conv1d

conv1d is conv2d with H=1, kernel `(1,k)`, padding `(0,0,l,r)`, and DRAM_HEIGHT slicing rejected (`QX/conv1d/conv1d.cpp`).

### Composite selection (QX/conv2d/conv2d.cpp)

| decision | rule | cite |
|---|---|---|
| L1 vs DRAM path | `slice_config.L1_FULL` → L1; no slice_config and input in L1 → L1; otherwise DRAM. A host input (`mem: null`) without L1_FULL goes DRAM. | `conv/conv2d/conv2d_utils.cpp:1624-1643`, `QX/conv2d/conv2d.cpp:2096` |
| 1x1 → matmul (`mm_conv`) | k=1x1, s=1, p=0, d=1, and shard_layout ≠ WIDTH | `conv2d_utils.cpp:553-564` |
| kernel-stride fold | auto when stride==kernel≠1, d=1, padded dims divisible, and (DRAM input and (RM or zero pad)) or HS input. Runs `ttnn::fold`; mm_conv is re-derived. | `conv2d_utils.cpp:1445-1528` |
| DRAM path, TILE input | `QX to_layout(RM)` first | `QX/conv2d/conv2d.cpp:1998-2010` |
| DRAM path, slices | `num_slices>0` is explicit. Otherwise `determine_slice_config` (**estimated** here from an L1 model). n==1 → `run_L1_op` on the full DRAM input, then `to_memory_config(DRAM)`. n>1 → `QX padded_slice` per slice, `conv2d_L1` (forced TILE output), `untilize` if the final layout is RM, then `QX slice_write`. | `QX/op_slicing/op_slicing.cpp:60-135, 245-320`, `QX/conv2d/conv2d.cpp:672-720` |
| 1x1 on WS input without shard_layout | `to_memory_config(DRAM)` first, because the Quasar matmul has no WS in0 path | `QX/conv2d/conv2d.cpp:687-695` |
| auto shard (input not sharded, no shard_layout) | HS unless BS is smaller and has ≥ grid.x cores, or WS is smaller (not for mm). 1D depthwise is always HS. **Estimated** with a per-core L1 model on 8x4; the true CB model is not ported. Shrink pins the result into `conv_config.shard_layout`. | `conv2d_utils.cpp:1232-1327`, `QX/conv2d/conv2d.cpp:478-563` |
| reshard | `needs_shard_or_reshard` when: host or interleaved input; non-BS COL_MAJOR; shard width % channel alignment; mm and BS with C ≠ cores_c·shard_w; mm and shard_h % 32. `reshard_if_not_optimal` marks `reshard(if_not_optimal)`, because whether the optimal grid differs depends on the device grid. | `conv2d_utils.cpp:699-847` |
| mm conv, RM input on BS/WS | `tilize` (QX tilize / to_layout, #13979 workaround) | `QX/conv2d/conv2d.cpp:207-219` |
| auto shard + mm | No sharding. Interleaved matmul (`qsr::MatmulUnifiedProgramFactory`, no program config). | `conv2d_utils.cpp:907`, `QX/conv2d/conv2d.cpp:1486` |
| halo | skipped only for WS + RM + no padding | `QX/conv2d/conv2d.cpp:1308-1336` |
| conv factory | input WS → `qsr::Conv2dWidthShardedProgramFactory`, else `qsr::Conv2dShardedProgramFactory` | `QX/conv2d/device/conv2d_device_operation.cpp` (select_program_factory) |
| mm factory | HS → 1D `mcast_in1` config; BS → 2D config | `QX/conv2d/conv2d.cpp:277-320, 1433-1442` |
| `memory_config` ≠ produced | `s2i` / `reshard` | `QX/conv2d/conv2d.cpp:1417-1420` |

**Env-gated paths (not modelled; the key assumes they are unset):**
- `TT_METAL_QSR_CONV_SPLIT_PROGRAM` forces no-spill: Program A `conv_tilize_only_metal2.cpp` + Program B `quasar matmul::linear`. With large per-core M it re-dispatches through conv2d_DRAM. See `QX/conv2d/conv2d.cpp:837-1100, 1336-1416`.
- `TT_METAL_QSR_CONV_UNPACK_TILIZE` is a probe kernel.

### Conv2dShardedProgramFactory flags (QX/conv2d/device/conv2d_op_sharded_program_factory.cpp)

| flag | source | cite |
|---|---|---|
| reader / compute kernel | BS → `reader_conv_activations_2d_mcast_*`; 1D depthwise → `reader_depthwise_conv1d` + `compute_depthwise_conv1d`; else the HS reader + `conv_bmm_tilize` | :1659-1690 |
| writer kernels | BS → 2D-mcast writer pair; else 1D sender/receiver | :1680-1690 |
| `dw1d` | groups==Cin==Cout, kh=1, H=1, no bias | `conv2d_utils.cpp:569-580` |
| `spill` (`in0_num_blocks_w>1`, `if constexpr (spill)`) | `conv_act_c_blocks`(BS cores_c) × (`filter_h` unless `full_inner_dim`). Activation reuse is forced off on Quasar (:631-637), so an HS conv without `full_inner_dim` slices by kernel row. | :751, :925-927, :990; kernel `conv_bmm_tilize_metal2.cpp:368` |
| `packer_l1_acc` | `packer_l1_acc && ((bias && nbw>1) \|\| nbw>2)` | :1176, `conv2d_utils.cpp:1437` |
| `untilize_out`, `packer_untilize` (`per_core_N≤8`, used only with untilize) | output_layout | :2349-2353; kernel :815 |
| `pack_relu` vs `ACTIVATION` defines | RELU → packer relu; other → unary defines | :1316, :1428-1435 |
| `FUSE_BIAS` | bias present | :2131, :2377 |
| `SKIP_MCAST` (reader BS / writer sender), `SKIP_ACT_MCAST` | `conv_skip_mcast`. BS: act skip if cores_c(in and out)==1, weights skip if nhw cores==1. HS: either skip only at 1 core. | `conv2d_utils.cpp:609-620`, :1880-1883, :2143, :2383 |
| `CHECK_SKIP_COMPUTE` | BS with input cores_c ≠ output cores_c. Output cores_c = `fcld_pad(Cout_tiles, grid.x)`, so it **depends on the device grid**. | :1318, `conv2d_utils.cpp:242-270` |
| `HAS_ACT_ROW_MAJOR` | BS | :2380 |
| `CONFIG_TENSOR_IN_DRAM` | conv_config.config_tensors_in_dram | :1884 |
| fp32 dest acc | compute_config | :656 |

`SPLIT_READER`, `ACTIVATION_REUSE` and `partials_cb_uses_output` are always off on Quasar (:637, :840, :1301). WH
records with `enable_activation_reuse=True` (the resnet stem) are downgraded with a warning.

Quasar hazard (not a key difference): with activation reuse requested, the host still prepares full-inner-dim
weights (`QX/conv2d/conv2d.cpp:1130`). The HS factory then slices by kernel row. That looks like a weight/K-block
layout mismatch, so the stem should be checked for PCC.

Conv2dWidthShardedProgramFactory (`QX/.../conv2d_op_width_sharded_program_factory.cpp:596-812`) flags: untilize,
packer_untilize, activation, `FUSE_BIAS`, `SKIP_MCAST`, `CONFIG_TENSOR_IN_DRAM`, fp32.

Matmul (1x1) flags:
- act, bias, fp32;
- `kspill` (HS only: `N_tiles·K_tiles > 512`, which forces `in0_block_w < K`, `QX/conv2d/conv2d.cpp:1460-1475`);
- mcast dims with >1 core, because receiver kernels exist only then.

## max_pool2d / avg_pool2d (QX/pool_generic)

Single factory: `qsr::Pool2D::MultiCore` (`QX/pool_generic/device/pool_op.cpp:221`). Composite:
1. DRAM input → sliced path (`determine_pool2d_execution_path`, `QX/pool_generic/generic_pools.cpp:993-1012`).
2. Interleaved L1 input → `QX to_memory_config` (i2s).
3. `QX halo`.
4. Pool.

| flag | rule | cite |
|---|---|---|
| reader/compute kernel | `return_indices` → `reader_mpwi` / `compute_mpwi`; else `reader_pool_2d` / `compute_pool_2d` | `QX/.../pool_multi_core_program_factory.cpp:362-368, 980, 1406` |
| `REDUCE_OP` | MAX / AVG | `pool/pool_utils.cpp:62-71` |
| `large_kernel` | kh·kw > 32 (16 if the last channel tile is ≤ a face) | `pool_utils.cpp:186-192` |
| `wide_reduction` | in_ntiles_c per shard > 8 (4 for large avg, 1 for mpwi) | `pool_utils.cpp:196-197`, QX factory :621-622 |
| `one_scalar_per_core` (`HAS_CONFIG` otherwise) | not avg, or divisor_override, or (no ceil pad and (count_include_pad or no pad)) | `pool_utils.cpp:49-58`, factory :1145-1147 |
| `OUTPUT_TILED` | output_layout TILE | :1149-1156, :1372 |
| `zero_pages` | TILE output in a bfp dtype. **bfp-only:** the shrunk resnet avg-pool records lose it (noted with `key_changed_by_dtype`). | :674-676 |
| `last_tile_partial`, in_tiled, scheme | as named | :764 |

Auto shard picks the smallest of HS/WS/BS by `calculate_L1_usage` (`pool_utils.cpp:515-533`). This is not modelled:
an unsharded input is assumed HS unless `applied_shard_scheme` is given. No tier-1 record hits it, since all pool
inputs are sharded.

## fold (ttnn.space_to_depth → QX/fold/fold.cpp)

| input | chain | cite |
|---|---|---|
| `use_transpose_as_fold`, sharded | pad > transpose(2,3) > pad > transpose(1,2) > transpose(2,3) > transpose(1,2) > slice | :155-284, :442-455 |
| `use_transpose_as_fold`, interleaved | (pad) > transpose / reshape_on_device chain > slice | :34-127 |
| NHWC or sharded L1 | i2s / halo > FoldMultiCore | :462-575 |
| otherwise | (pad) > FoldMultiCoreDRAM | :630-660 |

## conv3d / prepare_conv3d_weights

- **conv3d** has a single factory, `qsr::Conv3dProgramFactory` (`QX/conv3d/device/conv3d_device_operation.hpp:26`). Its code-path CTAs/defines are:
  - `HALO_MODE` (halo_buffer, :842);
  - reduction (C_in/C_in_block>1, :412);
  - spatial reuse (:118), dilation, groups (share_weights :716), padding mode;
  - output layout, fp32 operand split (:478).
  - A rank-5 (unprepared) weight adds the `prepare_conv3d_weights` device chain.
  - Not modelled: the mask mode, DRAM read staging and coalesced reads (geometry-derived).
- **prepare_conv3d_weights** is a device chain: `to_device > permute > (pad) > reshape > permute > reshape` (`QX/conv3d/prepare_conv3d_weights.cpp:160-205`).
- **prepare_conv_weights / prepare_conv_bias** are `HOST_ONLY`. They need host storage (`conv/conv2d/prepare_conv2d_weights.cpp:1056, 1832`) and end with a plain `to_device` copy.

All 24 conv3d and 9 prepare_conv3d_weights tier-1 records are unresolved (`expr`).

conv3d shrink: T/H/W reduced to the smallest volume keeping >=2 output positions; channels reduced to C_in = 2 x 32 (one 32-ch block when the original had no C_in reduction) and C_out = C_out_block = 32, weight [kvol*C_in, C_out], bias [1, C_out] (validate `QX/conv3d/device/conv3d_device_operation.cpp:164-260`: C_in % C_in_block, C_in_block % l1_align and kvol*C_in_block % 32 when split, C_in blocks <= cores, C_out_block % 32 dividing padded C_out). A "device grid" compute grid placeholder is pinned to [2, 1]. Pool cases whose key changes only because a bfp output is swapped to BFLOAT16 (`zero_pages`) set the top-level `key_changed_by_dtype` flag.

## neighbor_pad_halo / halo_scatter (multi-device spatial halo, tt_dit VAEs)

- **neighbor_pad_halo** (`experimental/ccl/neighbor_pad_halo`): `NpHaloProgramFactory`, always 2D (H+W, validate :45). Key properties:
  - padding_mode zeros/replicate;
  - padded input (`input_pad_h/w`);
  - fused interior copy (`padded_output` → `np_fused_scatter_writer`, :103-163);
  - the line class (1 / ≥2) of the H and W exchange axes. First/last device flags are runtime arguments (`neighbor_pad_halo_program_factory.cpp:486-506`), so a line of 2 runs the same kernels as a longer line; a middle device only combines both send directions (and places a mux on both direction cores, :386-392), which 2 devices already exercise one each.
  - The H/W mux writers depend on worker counts (:1001, :1043), so they are not modelled.
  - **Minimum mesh:** each mesh axis > 1 → 2. Galaxy/sc1 `[4,8]` → `[2,2]`, QB2 `[2,2]` → `[2,2]`. `num_links` is capped at 2.
- **halo_scatter**: single-device local scatter (`HaloScatterProgramFactory`, `halo_scatter_writer.cpp`). Its only code-path property is `border_only` (no interior reads, :55-80). It shrinks to mesh `[1,1]`.

All tier-1 records of both ops are unresolved (`expr`), so shrink only rewrites the mesh.

## Shrink

- **Dtype:** every BFLOAT8_B/BFLOAT4_B becomes BFLOAT16, never MX. The halo output is RM bf16/fp32, pool output RM must be BF16, and conv weights/output stay BF16. The only key change this causes is pool `zero_pages`.
- **Auto choices are pinned first.** The auto shard layout goes into `conv_config.shard_layout`. Auto slicing becomes an explicit `Conv2dSliceConfig`: `num_slices=2` for `DRAM:sliced`, and `{DRAM_HEIGHT, num_slices=1}` for `DRAM:single`. The small case then reproduces the large case's decision, which was estimated on 8x4.
- **Candidates:**
  - batch 1;
  - output H/W ≥ 2 where the original had ≥ 2 (edge and interior windows);
  - fold divisibility class kept;
  - channels from {8…1024} ≤ the original (depthwise keeps groups=C);
  - shard grids rebuilt from (0,0): HS n×1, WS 1×n, BS c×nhw.
- **Choice:** the fewest cores, then the smallest volume, that reproduces the key.
- **Pools** prefer 2 cores when the original was multi-core, so the halo neighbour exchange is exercised.

## Cases that need more than 2 cores

- **Block-sharded conv and 1x1-BS matmul** need 2x2 = 4 cores. With 1 core along nhw, `SKIP_MCAST` turns on for weights; with 1 core along C, `SKIP_MCAST` / `SKIP_ACT_MCAST` turn on for activations. A 2-core BS case is a different kernel build, and so is the 2D-mcast matmul (one mcast direction degenerates). 63 conv2d + 1 conv1d records shrink to 4 cores. They **cannot run on the 2-node emulator** without changing the key.
- **HS conv / HS 1x1 matmul** need ≥ 2 cores, because 1 core sets `SKIP_MCAST` / drops the mcast receivers. 2 cores is fine.
- **`CHECK_SKIP_COMPUTE` depends on the grid.** Output C cores = `fcld_pad(Cout_tiles, grid.x)`, so a BS key computed on 8x4 can flip on a 2x1 emulator grid. Re-key with `GRID_X, GRID_Y = 2, 1` for that device.

## Not modelled / approximations

- The exact `calculate_L1_usage_for_conv_op` / `determine_slice_config` / pool auto-shard L1 models. They are replaced by a per-core estimate, and only the binary choices are kept (pinned on shrink).
- `reshard_if_not_optimal` grid equality (kept as a "maybe" stage).
- Halo `ENABLE_PADDING` from snap-to-tile tail padding: the key uses conv padding / `config_tensors_in_dram` only (`QX/halo/device/untilize_with_halo_program_factory.cpp:252-255`).
- The env-gated Quasar split-program path.
- Coalesced depthwise reads / `use_partials_scratch` for 1D depthwise. No resolved tier-1 record is depthwise; LTX conv1d with groups=C is unresolved.
