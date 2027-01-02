# Kernel keys: matmul family

Code: `matmul.py` (`OPS`, `kernel_key(record)`, `shrink(record, two_node=False)`; self-check: `python3 matmul.py`).
Paths below are relative to `ttnn/cpp/ttnn/operations/`. Device model: Quasar tt-sim, 8x4 compute grid,
DRAM shards on **2 of the 4 DRAM banks** (`tt_metal/soc_descriptors/quasar_32_arch.yaml`), L1 large enough that the auto picker's
per-core factor is always 16.

Ops: `ttnn.matmul`, `ttnn.linear`, `ttnn.experimental.quasar.matmul`, `ttnn.experimental.quasar.linear`,
`ttnn.experimental.minimal_matmul`, `ttnn.experimental.minimal_matmul_split`,
`ttnn.experimental.dit_minimal_matmul_addcmul_fused`, `ttnn.sparse_matmul`.
(No separate `quasar.linear` factory set: it is the same device op as `quasar.matmul`.)

## Distinct program factories (10)

| factory | reached by |
|---|---|
| `MatmulMultiCoreProgramFactory` | `MatmulMultiCoreProgramConfig` (auto fallback) |
| `MatmulMultiCoreReuseOptimizedProgramFactory` | `MatmulMultiCoreReuseProgramConfig` |
| `MatmulMultiCoreReuseMcast2DProgramFactory` | `MatmulMultiCoreReuseMultiCastProgramConfig` |
| `MatmulMultiCoreReuseMcast1DProgramFactory` | 1D config (mcast_in0 / mcast_in1, or with prefetcher_pipes) |
| `MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory` | 1D config with `gather_in0` or a `global_cb` |
| `MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory` | DRAM-sharded config |
| `MatmulMultiCoreReuseBatchedHSDRAMShardedProgramFactory` | batched DRAM-sharded config (keyed, not shrunk) |
| `qsr::MatmulUnifiedProgramFactory` | quasar fork, no program config on Quasar (or `MatmulUnifiedProgramConfig`) |
| `MinimalMatmulProgramFactory` | minimal_matmul, minimal_matmul_split, dit_minimal_matmul_addcmul_fused |
| `SparseMatmulMultiCoreReuseMcast1DProgramFactory` / `...SpecFactory` | sparse_matmul (Spec only with prefetcher_pipes) |

The quasar fork with an explicit legacy config runs `qsr::` copies of the same legacy factories
(`experimental/quasar/matmul/device/matmul_device_operation.cpp:909-955`); the key prefixes them with `qsr::`.

## ttnn.matmul / ttnn.linear

### Factory = program-config type
`matmul/device/matmul_device_operation.cpp:2747-2785` (`select_program_factory`). There is no Quasar branch in
mainline selection: `grep is_quasar matmul/device/config` finds nothing. Quasar differences sit inside the
factories (NOC_0 forced, `disable_dfb_implicit_sync_for_all`, DRAM-sharded bank placement and no subblock widening:
`matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp:123-150, 207-249`; no FP32 SFPU bias:
`..._mcast_2d_program_factory.cpp:723-729`; no partials reload-to-dest with a fused bias:
`..._mcast_1d_program_factory.cpp:3550-3558`). None of these change the kernel set for a record, so they are not key
properties.

### Auto config (no `program_config`), `matmul/device/config/matmul_program_config.cpp`
`generate_matmul_program_config` (:994-1076):

| condition (in order) | result |
|---|---|
| A sharded, B unbatched, A WIDTH_SHARDED | 1D mcast_in0 from the shard spec (:676-764 in the file's `get_matmul_program_config`, i.e. :657+) |
| A sharded, B unbatched, A HEIGHT_SHARDED | 1D mcast_in1 |
| A sharded, B unbatched, A BLOCK_SHARDED on a >1x>1 grid | 2D (transpose_mcast = COL_MAJOR) |
| A sharded, B batched | Reuse |
| `core_grid` given | `create_matmul_program_config` (:429-655): B batched -> Reuse; narrow (h/w ratio > 8) or any dim <= 1 tile and A not block-sharded -> 1D systolic (mcast_in0 iff not tall; A HEIGHT forces tall, WIDTH forces wide); else 2D |
| `should_split_by_batch` (:946-992: all DRAM-interleaved, plain, both batched, small output) | `create_matmul_program_config(split_by_batch)` -> Reuse |
| otherwise | `create_simple_matmul_program_config` (:1202-1468) |

`create_simple_matmul_program_config`: all-DRAM-interleaved -> narrow (ratio > 8, or M or N <= 32) ? 1D (wide ->
mcast_in0, tall -> mcast_in1) : 2D (per_core_M = ceil(Mt/4), per_core_N = ceil(Nt/8), in0_block_w = Kt/8 or 1).
Otherwise blocks of 16x16 tiles: a single row of blocks -> 1D in0, single column -> 1D in1, a 2D block grid -> 2D,
one block (M,N <= 16 tiles) with interleaved output -> **MatmulMultiCoreProgramConfig**; output sharding forces
1D/2D per its layout (:1381-1408). The auto config depends on the device grid, so the key is for Quasar's 8x4.

### Bias / activation routing (`matmul/matmul.cpp`)
* `get_post_process_bias` (:165-249): bias is added by a separate `ttnn.add` (key `post_bias_add`) when B or bias is
  batched, bias narrower than N, bias rows not padded to one tile, explicit MultiCore config, or (auto, no core_grid)
  output not in DRAM / not all-DRAM-interleaved. Explicit Reuse config fuses only a full [M,N] bias.
* Activation (:403-425): with no `core_grid` the `activation=` argument is **never fused** -- it runs as a trailing
  `unary_chain` (key `post_unary`). With `core_grid` it is fused into the auto config. A program config's
  `fused_activation` is fused unless the bias is post-processed. Sharded operands + `activation=` FATALs (:310-317).
* Fused activation define: RELU -> `PACK_RELU`, else `SFPU_ACTIVATION` + the unary op's defines
  (`..._mcast_2d_program_factory.cpp:657-662`, same in 1D/DRAM-sharded). Key `act`.
* Fused bias: `FUSE_BIAS` (all mcast factories); Reuse also `BIAS_FULL_BLOCK`
  (`..._reuse_optimized_program_factory.cpp:452-457`).
* Transposes: 1D/2D/Reuse handle `transpose_a/b` in-kernel (`IN0/IN1_TRANSPOSE_TILE`); every other config gets a
  separate `ttnn.transpose` first (matmul.cpp:354-380). Key `tile_transpose` / `pre_transpose`.

### What is in the key (criterion: changes the factory, a kernel source file, or a compile-time define)
| key element | why | citation |
|---|---|---|
| in0 / in1 / out layout (interleaved collapsed; sharded keeps buffer) | `IN0_SHARDED`, `IN1_SHARDED`, `IN1_DRAM_WIDTH_SHARDED` / `IN1_DRAM_HEIGHT_SHARDED`, `OUT_SHARDED`, `BIAS_SHARDED`; sharded in0 selects `reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded_metal2.cpp` | `..._mcast_2d...cpp:683-711`; `..._mcast_1d...cpp:3618-3634, 3926-3929`; `..._reuse_optimized...cpp:420-431` |
| `bias` (fused) | `FUSE_BIAS` (+ `BIAS_FULL_BLOCK` in Reuse, `BIAS_PER_GROUP` in sparse) | `..._mcast_2d...cpp:651-656`; `..._reuse_optimized...cpp:452-457` |
| `act` (fused) | `PACK_RELU` or `SFPU_ACTIVATION` + unary defines | `..._mcast_2d...cpp:657-662` |
| `fp32_acc` | `FP32_DEST_ACC_EN`; with bias -> `MM_PARTIALS_RELOAD_ALIAS` | `..._mcast_2d...cpp:667-734` |
| `l1acc` (packer_l1_acc && K blocks > 1) | `PACKER_L1_ACC` | `..._mcast_2d...cpp:368, 664-666` |
| `tile_transpose` / `pre_transpose` | `IN0/IN1_TRANSPOSE_TILE`, or a separate transpose op before a MultiCore config | `..._mcast_2d...cpp:670-678`; `matmul.cpp:354-380` |
| `roles` (2D, minimal_matmul) | in0-receiver / in1-receiver kernel sources exist only with >1 core on that axis | `..._mcast_2d...cpp:761-764, 1362-1445` |
| `multi_core` (1D, sparse only) | `reader_bmm_tile_layout_in0_receiver_metal2.cpp` (mcast_in0) / `..._in1_receiver_writer_padding_metal2.cpp` (mcast_in1) built only with >1 core | `..._mcast_1d...cpp:4074-4080, 5806-5812` |
| `variant` (mcast_in0 / mcast_in1 / gather_in0) | different artifact builders and kernel sources | `..._mcast_1d...cpp:6705-6880` |
| `extract_shard_sub_blocks` (mcast_in1) | `EXTRACT_SHARD_SUB_BLOCKS` | `..._mcast_1d...cpp:5240-5251, 5445-5451` |
| `in0_multishard` (DRAM-sharded) | `IN0_MULTISHARD` | `..._dram_sharded...cpp:303-311, 415-417` |
| `multicore_pipeline` (DRAM-sharded) | `reader_dram_sharded_multicore.cpp` / `bmm_dram_sharded_multicore.cpp` + `DSMC_*` | `..._dram_sharded...cpp:1568-1697, 1862` |
| unified: `prefetcher_pipes` | `B_FROM_PREFETCHER_PIPES` | `quasar/.../matmul_unified_program_factory.cpp:305-310` |
| minimal: `in0_virtual_concat`, `swiglu`, `ternary`, `ternary_b_fp32`, `transpose_core_grid` | `IN0_VIRTUAL_CONCAT`, `FUSE_SWIGLU`, `FUSE_TERNARY`, `TERNARY_B_IS_FLOAT32`, `IS_OUTPUT_WRITER` placement | `minimal_matmul_program_descriptor.cpp:575-627` |
| sparse: `a_sparse`/`b_sparse`/`nnz_given`/`batch_valid_dfb`/`indices` | `BATCH_VALID_DFB` (Quasar, no nnz), sparse readers' mode | `sparse_matmul_multicore_reuse_mcast_1d_optimized.cpp:119, 145, 545-586` |

### Computed but removed from the key (no factory / source / define change)
`pad_M`, `pad_N` (partial last core row/col: runtime args), `out_multi_block`, `k_multi_block` (numeric; its define
effect is `l1acc`), `k_unaligned` / `k_padded` (`in0_last_ktile_w`, `padded_K_tiles` CTAs), `in0_idle_senders`
(extra instances of the same sender source), `in0_shard_multi_block`, `padding_only_banks`, `per_core_M_gt1`,
batching flags (`bcast_batch`, `in0_batched`, `in1_batched`, `fuse_batch`, `in0_batched_rows`),
`transpose_mcast` (placement), `in0_column_offset`, `untilize_out` (CTAs), `chunks_gt1`, `ternary_b_bcast`
(CTA / runtime arg), `dtypes` (bf16 / bfp / MX one class; FLOAT32 partials are covered by `fp32_acc`),
`config` (explicit vs auto), `post_bias_add` / `post_unary` (separate ops around the matmul),
`multi_core` for Reuse / MultiCore / DRAM-sharded (only more instances), and interleaved L1 vs DRAM.
So 640x320, 320x640 and 320x320 (M=1024) collapse to one 2D key.

## Quasar fork: ttnn.experimental.quasar.matmul / linear
`experimental/quasar/matmul/device/config/matmul_program_config.cpp:994-1042`: with no program config **on
Quasar** the op takes `MatmulUnifiedProgramConfig` (`qsr::MatmulUnifiedProgramFactory`) unless
`find_unsupported_feature` (`matmul_unified_plan.cpp:72-99`): transpose_a/b, untilize_out, global_cb, sub_device,
rank < 2, non-32x32 tiles -> legacy picker (same table as mainline). Placement (cores, C slices) is chosen by a perf
model (`choose_unified_placement`, :763+) that the key does not model -- shrinking dims to <= 2x2 tiles keeps it small.
Unified defines: `FUSE_BIAS`, `ACTIVATION` defines, `B_FROM_PREFETCHER_PIPES`
(`matmul_unified_program_factory.cpp:305-332`), fp32 unpack modes (:340-357). Bias is fused only if one row,
unbatched and no fp32 DST, else post-added (`quasar/matmul/matmul.cpp:113-123`); the user activation is fused into
the auto unified config (:265-273). The quasar Reuse factory never fuses bias (:300-303).

Note: the llama `graph_ops` harness reroutes `ttnn.linear`/`ttnn.matmul` records to the quasar fork with no program
config (`llama32_1b_quasar/tests/graph_ops/graph_case.py:1342-1390`). Records keep their own op name here; if the
tier-1 runner does the same reroute, key them as `ttnn.experimental.quasar.*` without the config.

## minimal_matmul family
One factory (`experimental/minimal_matmul/device/minimal_matmul_device_operation.hpp:43`, built by
`minimal_matmul_program_descriptor.cpp`). Defines: `FUSE_BIAS`, `FUSE_SWIGLU`, `FUSE_TERNARY`,
`TERNARY_B_IS_FLOAT32`, `IN0_VIRTUAL_CONCAT` (list input), `IS_OUTPUT_WRITER` on the in0 or in1 DM kernel by
`transpose_core_grid = M > N` (:211, 575-627), activation defines (:850-856). Key adds
`roles` (cores along each mcast axis) and `fp32_acc`. Quasar: the
grid may be 1xN / 1x1 (`minimal_matmul_device_operation.cpp:381-388`; WH/BH need >= 2x2) and SwiGLU always takes
the epilogue (:586). With no `config` the op uses the **whole device grid** (8x4 = 32 cores), so `shrink` adds a
`MinimalMatmulConfig` (block sizes are numeric CTAs only).

## sparse_matmul
`matmul/device/sparse/sparse_matmul_device_operation.cpp:219-225`; mcast_in0 only
(`sparse_matmul_multicore_reuse_mcast_1d_optimized.cpp:233`). Key: `nnz_given`, `batch_valid_dfb` (Quasar: no nnz
and no indices -> `BATCH_VALID_DFB` path, :119, 145, 583-586), `indices` (gather mode), `bias` (`FUSE_BIAS` +
`BIAS_PER_GROUP`), a/b sparse flags, `multi_core`, fp32 / l1acc. Shrink caps every batch / expert dim at 2
and rebuilds the sparsity tensor (`[1.., batch_length/batch_length_B, batch_length_B]`) and nnz (equal to the batch
length if it was, else below it). **Caveat:** nnz must equal count_nonzero(sparsity) at runtime (#45943) -- the
test must generate sparsity data with exactly that many non-zeros. Indexed (indices) records are not shrunk.

## Block-float -> MX in shrink
A shrunk record never keeps `BFLOAT8_B`/`BFLOAT4_B` (also in `dtype` kwargs and outs, and also when the record is
returned otherwise unchanged): they become `MXFP8_E4M3`, else `BFLOAT16`. If the swap changed the key, the record
gets `key_changed_by_dtype = True` and a "bfp-only path unreachable on Quasar" note (never happens with this
model: the dtype is not a key property). Matmul (mainline `is_floating_point` includes MX; the quasar fork's
validate states the kernels are format-agnostic, `quasar/.../matmul_device_operation.cpp:1100-1136`) and sparse_matmul
accept MX; the dtype is not in the key (MX unpacks to Float16_b, same kernels). Fall back to BFLOAT16 (with a note):
minimal_matmul family (`dtype_supported` takes only BF16/BFP8/BFP4/FP32, `minimal_matmul_device_operation.cpp:178-186`),
matmul with transpose_a/b or a non-tile-aligned K, and any **bias** tensor (MX bias rejected). The qwen3_vl
`graph_case` DTYPE table must know `MXFP8_E4M3` to materialize these.

## Shrink limits / cases that cannot go below 2 cores
* **2D mcast** (`MatmulMultiCoreReuseMultiCastProgramConfig`, auto 2D): `roles` needs >= 2 cores on both axes ->
  shrinks to **2x2 = 4 cores**. Mainline factories build degenerate one-row/column mcasts through the
  `kernel_lib` `Mcast` helper (`..._mcast_2d...cpp:1708-1767`); the quasar fork copies have an explicit single-row/col
  "+1 corner" clamp (`quasar/.../matmul_multicore_reuse_mcast_2d_program_factory.cpp:1164-1170, 2640, 4468`). So a 2x1
  run is legal, but it drops the in1-receiver (or in0-receiver) kernel: `shrink(r, two_node=True)` ignores `roles`
  and produces that 2-core variant for the two-node emulator.
* **minimal_matmul**: same `roles` rule -> 2x2 (4 cores); `two_node=True` gives 2x1 / 1x2 (Quasar allows it).
* **Auto all-DRAM 2D**: the shape must be non-narrow with M, N > 32, which already gives >= 2x2 blocks on 8x4.
* **DRAM-sharded**: workers = DRAM banks with data (<= 2 on tt-sim); IN0_MULTISHARD with packer L1 acc needs 4 in0
  storage cores (blocks x shards-per-block must equal the storage-core count). Records
  captured on WH/BH have 12/8-bank in1 grids that do not exist on Quasar; shrink rewrites in1 to 2 banks.
* **global_cb / prefetcher_pipes with a note-only ring config** (`"prefetcher ring config"`): the runtime drops both the
  global_cb and the note-only program_config (graph_case `global_cb -> _DROP`, `_notes_only_cfg` -> op default), so
  K/N are not coupled to a ring: shrink to K = N = 2 tiles (K multi-block keeps PACKER_L1_ACC), in0 on 2 cores.
  With explicit config fields the explicit-candidate search is used instead.
* **Not shrunk** (returned unchanged with a note): gather_in0 rings that no 2-core ring preserves, indexed
  sparse_matmul, unresolved (`expr`) records.
* Auto-config emulation assumes all CBs fit L1 (true on Quasar; on WH/BH `get_multi_dim_per_core_factor` may shrink
  out blocks -> `out_multi_block`, not modelled for auto configs). Unified placement (cores, C slices) is not modelled.
* Not modelled: tiny tiles / `output_tile`, `in0_column_offset` geometry, BatchedDRAMSharded shrinking,
  `matmul_model_config` opt-in picker (`ttnn.CONFIG.matmul_model_config`, matmul.cpp:451-460).
