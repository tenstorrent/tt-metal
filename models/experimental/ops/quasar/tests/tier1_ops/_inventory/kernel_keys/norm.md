# Kernel keys: normalization family (`norm.py`)

`kernel_key(record)` returns the program factory selected on **Quasar**, followed by **only** the properties that change one of these:
- the factory,
- a kernel source file,
- a compile-time define, or
- a compile-time arg that gates `#if` / `if constexpr`.

The define or arg is cited next to each key field (also as inline comments in `norm.py`). Things that only change runtime or numeric values collapse, including:
- shapes and trip counts,
- a partial last core,
- grid geometry that only feeds core ranges or runtime args,
- shard layout name, non-rectangular grids, `mcast_1d`, `inplace`,
- the sharded `legacy_reduction`, which is stored but never emitted.

For example, 320x320, 640x320 and 320x640 give one case for layer_norm, rms_norm and softmax; the self-check asserts this.

`fp32_dest_acc_en` and `math_approx_mode` are kept. The JIT emits them as `DST_ACCUM_MODE` / `APPROX` defines, and several factories also pass them as compile-time args (`fp32_dest_acc_en` / `float32_dtype` / `ENABLE_FP32_DEST_ACC` / `EXP_APPROX`).

`shrink(record)` returns the smallest record with the same key and always re-checks the key itself. Run `python norm.py` for the self-check: 39 examples, 32 distinct keys.

Paths below are relative to `ttnn/cpp/ttnn/operations/normalization/` unless they start `experimental/`.

## Dtype rule
- No shrunk record keeps BFLOAT8_B or BFLOAT4_B, residual and affine tensors included.
- **MXFP8_E4M3** goes only where Quasar accepts MX: the input and the output dtype of `LayerNormDeviceOperation` (`layernorm/device/layernorm_device_operation.cpp:97-110`). These are the plain, sharded, sharded pre/post and dit_rms_unary records.
- Everything else gets BFLOAT16: residual, gamma/beta, stats, masks, and every other op. Those ops reject MX:
  - group_norm takes BF16/FP32 only (`groupnorm/device/groupnorm_device_operation.cpp:185`);
  - softmax takes FP32/BF16/BF8_B (`softmax/device/softmax_device_operation.cpp:180-186`);
  - the interleaved distributed ops take BF16/BF8_B/FP32 (`layernorm_distributed/device/*_device_operation.cpp:50,:43`);
  - the DiT ops do not accept MX either.
- If the converted dtypes change the key, the shrink still converts them. It sets `shrunk["key_changed_by_dtype"]=True` and writes a note. None of the examples trigger this, because the input dtype is not a key field.

## LayerNorm / RMSNorm (`LayerNormDeviceOperation`)

These ops route here: `rms_norm`, `layer_norm`, `experimental.dit_rms_norm_unary_fused`, and the *sharded* `*_pre/post_all_gather`.

**Factory** (`layernorm_device_operation.cpp:24-37`):
- If the input is sharded, or the program config is `LayerNormShardedMultiCoreProgramConfig`, the factory is `LayerNormShardedProgramFactory`. An interleaved input can take this path too.
- Otherwise it is `LayerNormMultiCoreProgramFactory`.
- A sharded input with no config gets `create_layernorm_program_config` (`layernorm_common.cpp:11`).

**Default fp32_dest_acc_en:**
- layer_norm: True (`layernorm.cpp:15`).
- rms_norm: True, but False with a ROW_MAJOR gamma/beta or a sharded subblock_w > 4 (`rmsnorm.cpp:61-74`).
- distributed ops: False.
- dit_rms_unary: True only for a FLOAT32 input (`dit_rms_norm_unary_fused.cpp:45`).

### `LayerNormMultiCoreProgramFactory`
| key field | gate |
|---|---|
| norm | `RMSNORM` define (`layernorm_op_multi_core.cpp:894,1071`) |
| residual | `FUSE_PRE_ADD` (`:886,1060`) |
| gamma / beta (None/TILE/RM) | `FUSE_GAMMA`/`FUSE_BETA`; RM → `reader_unary_interleaved_ln_rm_gb.cpp` (`:862-867`) |
| input ROW_MAJOR | `TILIZE_IN`/`UNTILIZE_OUT` + RM writer (`:898,993`) |
| large_tensor | `layernorm_large_tensor.cpp` + large reader (`:856,1016`); decided by the `select_plan` L1 fit (`:322-357`) |
| use_welford | welford sources / `USE_WELFORD` (TT_FATAL on Quasar, `layernorm_device_operation.cpp:398`) |
| fp32 | `fp32_dest_acc_en` CT → `FLOAT32_DTYPE` constexpr (`kernels/compute/layernorm.cpp:72`) |
| float32_reduction (fp32 && !legacy_reduction) | CT → `FLOAT32_REDUCTION` template arg (`layernorm.cpp:73,242`) |
| activation | `ACTIVATION` defines (dit unary) |

The large_tensor fit is modelled with `QUASAR_USABLE_PROGRAM_L1 = (4 MiB-256 KiB)*0.95`, which is an estimate.

Shrink sets H=64, which gives 2 cores (tile rows are split over the grid, `:262`). W goes down to at most 256, keeping W%32. A large_tensor record keeps its W.

### `LayerNormShardedProgramFactory`
| key field | gate (`layernorm/device/sharded_layernorm_factory_helpers.cpp`) |
|---|---|
| norm, stage | `RMSNORM`; pre/post/plain kernel sources (`KernelPaths::get` `:482-512`) |
| residual, gamma, beta (RM) | `FUSE_PRE_ADD/GAMMA/BETA` (`:853-859`); RM → `writer_unary_sharded_ln_rm_gb.cpp` |
| gamma FLOAT32 | `gamma_is_float32` CT (`:984`) |
| interleaved input / output | `in0_interleaved`/`out_interleaved` CTs (`:988-990`); `OUT_SELF_LOOP` (`:1249`) |
| row_wise | `row_major` CT (`:877,904`) |
| use_mcast (num_blocks > 1) | the receiver kernel instance exists |
| two_stage_reduce | `TWO_STAGE_REDUCE` (`:965,1240`) |
| has non-all-to-all workers (`num_blocks > num_cores_all_to_all`, `:205-240`) | a second kernel instance without `IS_ALLGATHER_WORKER` (`:1246`) |
| do_col_mask (logical K%32 && !welford && stage != POST) | `DO_COL_MASK` (`layernorm_op_multi_core_sharded.cpp:323`, helpers `:1071,1233`) |
| writes_back (POST with resharded output) | absence of `SKIP_WRITE_BACK` (`:1063`) |
| use_welford, fp32, activation | `USE_WELFORD`; `float32_dtype` CT (`:1089`); activation defines |

Shrink searches rectangular grids, fewest cores first, together with block_h. It uses a 1-D width split, retags the input as WIDTH_SHARDED (the layout name is not a key field), sets block_w=subblock_w, and keeps K%32.

## Interleaved distributed ops (`layernorm_distributed/device/`)
**Pre** (`layernorm_pre_all_gather_device_operation.cpp:15-32`):
- `use_2d_core_grid` → `LayerNormPreAllGather2DProgramFactory`. It has its own reader and compute, and `IS_MERGE_CORE`.
- Default config with use_welford → `LayerNormPreAllGatherWelfordProgramFactory`.
- Otherwise `LayerNormPreAllGatherProgramFactory`.
- Key: norm (compute source `:210-214`), residual (`FUSE_PRE_ADD` `:225`), fp32.

**Post:**
- use_welford → `LayerNormPostAllGatherWelfordProgramFactory`, else `LayerNormPostAllGatherProgramFactory`.
- Key: norm (`:321-325`), gamma/beta (`FUSE_GAMMA/BETA` `:337-340`), fp32, float32_reduction (`:319`).
- `use_2d_core_grid` only changes runtime args (`:563`), so it collapses.

**Quasar: every one of these factories TT_FATALs** in `gen1_compute_config` (`layernorm_distributed_metal2_helpers.hpp:71-77`). A note is added to the record. Shrink sets H=64; the 2D pre factory uses H=32, W=64.

## GroupNorm (`ttnn.group_norm`)
**Factory** (`groupnorm_device_operation.cpp:20-50`):
- Sharded input → `GroupNormShardedProgramFactory`.
- Otherwise compute `nvc = compute_num_virtual_cols(grid.x,G,C)` and `nvr = (grid.x/nvc)*grid.y`. If `N >= nvr` the factory is `GroupNormNoMcastProgramFactory`, else `GroupNormMcastProgramFactory`.
- The grid is the `core_grid` argument, or `find_expected_dram_grid(8,4,...)` when absent (`groupnorm.cpp:413-439`). Shrink always writes an explicit `core_grid`.

Key fields shared by all three factories:

| key field | gate |
|---|---|
| tilize_in, untilize_out | `TILIZE_IN`/`UNTILIZE_OUT` |
| gamma, beta | `FUSE_GAMMA`/`FUSE_BETA` |
| input_mask given | `MASK_SYNTHESIZE` when absent |
| pad_correction (H*W%32, non-welford) | `PAD_CORRECTION` define / `has_row_mask` CT |
| welford | welford sources (TT_FATAL on Quasar, `:191`) |
| fp32 | `DST_ACCUM_MODE` |
| fp32 or FLOAT32 input | `enable_fp32_reconfig` CT (`groupnorm_program_utils.hpp`) |

Sharded only:
- `READER_REPACK` (per_core_N%32).
- `FUSE_NEGATIVE_MASK` (negative_mask given).
- use_mcast: either the receiver kernels exist, or `COMPUTE_OWNS_EX_PARTIAL` applies (`groupnorm_sharded_program_factory.cpp:380,479,528-545,686-699`).
- Shard layout and orientation only steer host mcast-group building (`:384-470`), so they collapse.

Shrink searches grids from fewest cores, plus HEIGHT/BLOCK layout, the group count (keeping channels per group), N and H*W. Each candidate is validated against a Python copy of the sharded TT_FATALs and `validate_dram_grid`. The mask, the RM weight/bias (`create_group_norm_weight_bias_rm` layout) and the output are resized to match.

Quasar notes: interleaved ROW_MAJOR TT_FATALs off Wormhole (`groupnorm.cpp:388`). The negative-mask L1-overlap synthesis (`groupnorm.cpp:92-188`) is not modelled.

Host-only helpers have no device program: `dram_group_norm_virtual_columns`, `create_group_norm_weight_bias_rm`, `create_group_norm_input_(negative_)mask`, `determine_expected_group_norm_dram_grid_size`, `create_layer_norm_reciprocals`. They get the key `("HOST_ONLY", op)` and are left unchanged.

## Softmax
**Factory** (`softmax_device_operation.cpp:121-172`):
- In-place / scale_mask ops with `SoftmaxShardedMultiCoreProgramConfig` → `SoftmaxShardedProgramFactoryAttentionOptimized`.
- Those ops otherwise, and `softmax` on the last dim with rank ≤ 4 → `SoftmaxProgramFactoryAttentionOptimized`.
- `softmax` on other dims or rank > 4 → `General{W,H}{Small,Large}` or `GeneralCLarge`. The moreh kernels and the small/large choice use `L1base + CB <= 512 KiB`.

| key field | gate |
|---|---|
| large (attention) | `softmax_large_tensor.cpp` + large reader (`softmax_program_factory_attention_optimized.cpp:122-207`) |
| sharded reader | `reader_unary_sharded_sm{,_rm_mask,_causal_mask_hw_dims}.cpp` (sharded factory `:282-288`) |
| mask / causal | `FUSED_SCALE_MASK` / `CAUSAL_MASK` |
| sharded causal mask | `SHARDED_CAUSAL_MASK`; a non-causal mask's memory layout collapses |
| logical W%32 (small kernel) | `MASK_PADDED_DATA` |
| numeric_stable / fp32 / approx | `NUMERIC_STABLE` / `ENABLE_FP32_DEST_ACC` / `EXP_APPROX` (General: `FP32_DEST_ACC_EN`) |

**Defaults:**
- fp32: True with the default config; with the sharded config, True only for a FLOAT32 input.
- math_approx: True unless the input is FLOAT32.
- numeric_stable: True for softmax, scale_mask_softmax and softmax_in_place; False for the scale_mask in-place ops.

There are no host-side Quasar rejections.

**Shrink:**
- Sharded: 2-core height shard, `[1,1,64,64]`.
- Interleaved: H=64, W ≤ 256 keeping W%32. Masks are resized to match.

## DiT ops
| op | factory | key fields |
|---|---|---|
| `dit_fused_distributed_rmsnorm` / `_layernorm` | `DitFusedDistributedRmsnormMeshWorkloadFactory` | norm (compute source + `norm_type` CT); is_tp_1 (CT, writer source, forwarder kernels); per_head_norm, fuse_rope, per_head_rope CTs; weight/bias mode (has / per_token / per_batch CTs, `program_factory.cpp:577-592`); `AFFINE_TILE_ROW_MAP`; row_capacity; use_recip_lut CT; **wide** (≥ 64 tile cols ⇒ `streaming_low_l1`/`block_major_post` CTs, `:152-260,:862-877`, approximated) |
| `dit_layernorm_pre_allgather` | `PreAllGatherWelfordProgramFactory` | fp32 only (no `#if` paths) |
| `dit_layernorm_post_allgather` | `PostAllGatherWelfordProgramFactory` | gamma/beta (`FUSE_GAMMA/BETA` `:172-180`), fp32 |

**Shrink:**
- Rows go down to 64.
- Width goes down when it gates nothing:
  - pre/post: W=256, with the reciprocal LUT and gamma resized;
  - fused: W = max(32·heads, 64), skipped when wide or when RoPE is fused.
- `dit_fused_rms_tp1` (3072 = 96 tile cols) keeps its width because it selects the streaming / block-major path.

Quasar notes:
- The DiT host code has no Quasar checks, and the DiT welford kernels have not been verified on Quasar.
- With ring > 1 the fused op is a true multi-device CCL.

## `ttnn.fused_rms_minimal` (`experimental/ccl/rms_allgather/`, CCL-fused)

RMS pre + stats all-gather + RMS post in one op. There is a single factory, `RMSAllGatherProgramFactory`, and no Quasar-specific checks were found. It is keyed like a CCL, using the `ccl.py` helpers.

Key: `(factory, topology, ring_class, axis, num_links==1, has_residual, has_weight, skip_write_back, num_blocks>1, two_stage, has_non_a2a, fp32)`.

| field | gate |
|---|---|
| topology | Default is `Linear` (rms_allgather_nanobind.cpp:58). It then goes through `get_usable_topology` (device_operation.cpp:332): Ring falls back to Linear when the axis is not wrap-wired. |
| ring_class / axis | ccl.md conventions: ring_even→4, ring_odd→3, line3+→3, line2→2. Mesh `[1,n]` for axis 1, `[n,1]` for axis 0. |
| num_links==1 | `if constexpr (num_links == 1)` in rms_writer.cpp. Shrink caps links at 2. |
| has_residual | FUSE_PRE_ADD (factory :459) |
| has_weight | FUSE_GAMMA (factory :451) and the writer `fuse_gamma` CT arg |
| skip_write_back | SKIP_WRITE_BACK (:745). True when the output shard spec equals the input shard spec (:149). memory_config defaults to the input memcfg. |
| num_blocks>1 | `if constexpr (num_blocks > 1)` in the sender reader |
| two_stage | grid x>1, x<=cw.x, y>1 (factory :58-78) |
| has_non_a2a | `num_blocks - num_cores_all_to_all > 0`. num_cores_all_to_all is 1, or grid y when two_stage. Gates the second kernel instance with `is_all_to_all_worker=0`. |
| fp32 | fp32_dest_acc_en (default false, :328). Stats dtype must match. |

Dtype: the input accepts only FP32/BF16/BFLOAT8_B, so no MX; bfp becomes BFLOAT16 plus a note.

Minimum mesh: the galaxy records (8x4, axis 1, Ring 4, wrap-wired) shrink to mesh `[1,4]` with ring_size 4 and wraps=True (ring_even).

Shrink:
- Input `[1,1,32,ncores*block_w*32]`, WIDTH_SHARDED from (0,0).
- Two-stage records use a 2x2 grid. 4 cores are needed: two_stage and has_non_a2a require y>1 and x>1.
- Weight is resized to K/32 sticks. Stats are `[1,1,32,ring*32]` on one spare core.
- A resharded output becomes one other core with full width. A null memory_config stays null.
- The `global_semaphore` core range must cover the shrunk grid (noted in the record).

## `ttnn.experimental.dit_fused_distributed_groupnorm` (+ `_create_stats_buffer`)

Source: `experimental/ccl/dit_fused_distributed_groupnorm/`. The single factory, `DitFusedDistributedGroupnormProgramFactory`, reuses the stock welford GN kernels. When ring>1 it also builds `dit_fused_norm_forwarder.cpp`.

Key: `(factory, ring>1, has_weight, has_bias, has_receivers, GROUP_SIZE_SMALLER_THAN_TILE_W, GROUP_SIZE_IS_POWER_OF_2, enable_fp32_reconfig, activation)`.

| field | gate |
|---|---|
| ring>1 | `GN_DISTRIBUTED_AG` reader define plus the forwarder kernel (factory :509, :595). ring = mesh dim of cluster_axis. |
| has_weight / has_bias | FUSE_GAMMA / FUSE_BETA defines and do_gamma / do_beta CT args (:501-505) |
| has_receivers | `welford_reader_mcast_receiver_unary_gn.cpp` exists when num_virtual_rows>1 (:537). Computed on the Quasar 8x4 grid (:101-122). |
| group-size flags | Named CT args (reader); cpg<32 also adds the row-stats CB |
| enable_fp32_reconfig | CT arg; any of input/mask/gamma/beta not bf16 |
| activation | ACTIVATION compute defines (:663) |

Not gates:
- Input must be BF16 TILE INTERLEAVED (no MX), so welford_fp32_alias is always false.
- fp32_dest_acc_en=true is required (:188).
- Topology, H and the exact C only change runtime values.

Shrink:
- Mesh is kept, as for dit_fused_distributed_rmsnorm.
- H drops to the smallest of 32/64/128 that keeps has_receivers.
- (C, G) drop to the smallest pair with the same group-size flags. The real records become C=32, G=2.
- Mask is `[1,G,32,span*32]`; RM gamma/beta are resized to match.

Quasar: this op runs the same Metal 2.0 kernels as interleaved `ttnn.group_norm` welford (`welford_groupnorm_metal2.cpp` and its readers and writer). The single-device cases pass on ttsim; the multi-device cases (stats all-gather over fabric) have not been run on Quasar.

`_create_stats_buffer` only calls `gn_make_sizing` and `create_device_tensor`, so it has no kernel and is keyed `HOST_ONLY`. Its shrink applies the same (C, G) so it stays paired with the groupnorm call.

Extraction quirk: some records encode shard grids as `"WxH"`. The grid helpers now read that as `[[0,0,W-1,H-1]]`.

## Caveats
- Several variants depend on L1 and use estimated Quasar L1 constants:
  - the LayerNorm large_tensor choice;
  - the softmax large/small choice;
  - the DiT `wide` threshold, which uses the op's hard-coded 1.5 MB budget.
- A 3 MiB Quasar part lowers the LayerNorm and softmax thresholds.
- `ROWS_PER_PASS` in sharded softmax is WH-only and is ignored.
- `legacy_rsqrt` is unused on the host.
- Records with unresolved `expr` values get the key `UNRESOLVED` and are left unchanged.

## Cases that need more than 2 cores (all fit in 8x4)

- `fused_rms_minimal` two-stage reduce (galaxy decode): 2x2 = 4 cores, mesh [1,4].
- Row-major two-stage reduce (e.g. llama decode rms_norm on 8x2, TG pre/post): **4 cores** (2x2). The TWO_STAGE_REDUCE define needs grid.x > 1 and grid.y > 1.
- Block-sharded and non-rectangular LayerNorm, and block-sharded group_norm, now shrink to ≤ 2 cores, because layout, rectangularity and orientation are no longer key fields.

## Shrink-size note (largest-tensor pass)
- LayerNormMultiCoreProgramFactory large-tensor path: width binary-searched to the smallest tile count that still
  fails the L1 fit (`_min_large_w`, same W % 32), and one tile-row instead of two
  (dit_rms_norm_unary_fused [1,384,53248] -> [1,32,18976], 0.61M).
