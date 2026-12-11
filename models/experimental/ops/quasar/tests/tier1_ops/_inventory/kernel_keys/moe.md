# MoE / DeepSeek-prefill kernel keys

`moe.py` exposes `OPS`, `kernel_key(record)`, `shrink(record)` and `QUASAR_STATUS` / `quasar_status(op)`. Run
`python3 moe.py` for the self-check: about 130 hand-built records plus every matching record in `../extract/*.json`,
204 in total. It asserts `kernel_key(shrink(r)) == kernel_key(r)`, that no BFLOAT8_B / BFLOAT4_B survives, and that
duplicates collapse.

Static analysis only (nothing built or run). Paths are relative to `ttnn/cpp/ttnn/operations/`:
- `DP` = `experimental/deepseek_prefill/` (the mainline op the models call);
- `QDP` = `experimental/quasar/deepseek_prefill/` (the Quasar copy, bound as `ttnn.experimental.quasar.deepseek_prefill.*`).

`OPS` lists both prefixes.

## Quasar status (the key output)

There are two ways an op fails on Quasar:
- **Gen1 factories.** A Gen1 `ProgramDescriptor` / `KernelDescriptor` factory reaches `CreateKernel` (`tt_metal/impl/program/program.cpp:618`) and then `TT_FATAL("DataMovementKernel is not supported on Quasar")` (`tt_metal/impl/kernels/kernel.hpp:671-673`; the ComputeKernel twin is at `:880`).
- **Fabric CCLs.** No fabric CCL can run on Quasar (see `ccl.md`, "Quasar and tt-sim").

In commit `2a4018443ba` (#66137) the whole `deepseek_prefill` directory was copied to `QDP`. Commit `2d3fd51973e` (#67294, "Quasar Deepseek Prefill Metal 2.0 Ports") then ported only some of the ops. The table below records each op's state.

| Op | Builds for Quasar? | Why |
|---|---|---|
| deepseek_prefill.extract | **YES** (use QDP copy) | QDP factory is Metal 2.0 (`QDP extract/device/extract_program_factory.cpp:103-219`, DFB + KernelSpec); DM kernels have `ARCH_QUASAR` guards (`reader_extract.cpp:45`). Mainline DP factory is Gen1. |
| deepseek_prefill.insert | **YES** (QDP) | Same as extract (`QDP insert/device/insert_program_factory.cpp`). |
| deepseek_prefill.masked_bincount | **YES** (QDP), but needs 8 cores | It uses a fixed 8-core row (0,0)-(7,0) (`QDP masked_bincount/device/masked_bincount_program_factory.cpp:51-55`). It fits tt-sim's 8x4 grid, **not** the 2-node emulator. |
| deepseek_prefill.mhc_split_sinkhorn | **YES** (QDP) | Metal 2.0 (`QDP .../mhc_split_sinkhorn_program_factory.cpp`); compute has `#ifdef ARCH_QUASAR` (`kernels/compute/mhc_split_sinkhorn_compute.cpp:203`). |
| deepseek_prefill.offset_cumsum | **device op YES**, op as called: multi-device NO | The QDP composite calls mainline `ttnn::all_gather` (`QDP offset_cumsum/offset_cumsum.cpp:20-45`), a fabric CCL. Only the 1-core `OffsetCumsumProgramFactory` is Metal 2.0. |
| deepseek_prefill.post_combine_reduce | **YES** (QDP) | Metal 2.0 (`QDP post_combine_reduce/device/post_combine_reduce_program_factory.cpp`); kernels have `ARCH_QUASAR` guards. |
| deepseek_prefill.rotary_embedding_indexed | **YES** (DP and QDP) | Both are Metal 2.0 (`MeshWorkloadFactory`, KernelSpec). |
| deepseek_prefill.moe_grouped_topk | **NO** | Gen1 ProgramDescriptor in both DP and QDP (`DP moe_grouped_topk/device/moe_grouped_topk_program_factory.cpp:339-368`). Compute also branches `#if defined(ARCH_BLACKHOLE)` (`moe_gate_common_compute.hpp:39`). |
| deepseek_prefill.unified_routed_expert_moe | **NO** | Gen1 (`DP unified_routed_expert_ffn/device/unified_routed_expert_ffn_program_factory.cpp:169`). It is also **BFLOAT8_B-only**: a TILE x must be BF8 (`..._device_operation.cpp:93`), and ROW_MAJOR x is packed to Bfp8_b internally (`program_factory.cpp:430`). SiTU-GLU / clamped-SiLU-GLU are Blackhole-only (`device_operation.cpp:70-76`). |
| deepseek_prefill.update_padded_kv_cache | **NO** | Gen1 KernelDescriptor (`DP update_padded_kv_cache/device/update_padded_kv_cache_device_operation.cpp:751,783`). The QDP copy is also Gen1. |
| deepseek_prefill.dispatch | **NO** | Gen1, plus fabric (`DP dispatch/device/dispatch_program_factory.cpp:700-934`). |
| deepseek_prefill.combine | **NO** | Gen1, plus fabric (`DP combine/device/combine_program_factory.cpp:45-1111`). |
| deepseek_prefill.dispatch_fabric2d | **NO** | Gen1, plus a wrapped fabric ring of ≥4 devices. |
| experimental.deepseek.moe.deepseek_moe_gate | **Host YES, kernel JIT NO** | Host is Metal 2.0 (`experimental/deepseek/moe/deepseek_moe_gate/device/deepseek_moe_gate_program_descriptor_builder.cpp:123-231`). The compute pulls custom LLKs `#ifdef ARCH_BLACKHOLE … #else wormhole_b0` (`device/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_moe_gate.h:10-18`). With no Quasar variant, a Quasar build includes WH LLK headers. |
| experimental.deepseek_moe_post_combine_tilize | **YES** | Metal 2.0 KernelSpec/DFB. `fast_tilize_init` has a Quasar branch (`tt_metal/hw/inc/api/compute/tilize.h:272-274`). |
| experimental.moe_gpt | **NO** | Gen1 (`experimental/ccl/moe_gpt/device/moe_gpt_program_factory.cpp`). The w0 CB is hard-coded **Bfp4_b** (`:94`). It needs one matmul core per DRAM bank, and the weights are packed per bank (`moe_gpt_device_operation.cpp:28-48`). |
| experimental.topk_router_gpt | **NO** (TT_FATAL) | Host is Metal 2.0, but it needs ≥ 8 DRAM-bank-aligned workers (`experimental/topk_router_gpt/device/topk_router_gpt_program_factory.cpp:89-106`). Quasar tt-sim (`tt_metal/soc_descriptors/quasar_32_arch_ttsim.yaml:15-17`) has **2** DRAM channels. The key returns `FATAL` for a Quasar SKU. |
| moe_routing_remap | **NO** | Gen1 `SingleCore` (`data_movement/moe_routing_remap/device/moe_routing_remap_program_factory.cpp:32-54`). |
| dram_prefetcher | **global_cb path NO; prefetcher_pipes path YES** | `DramPrefetcherProgramFactory` (global CB, which is what the models use) is Gen1 KernelDescriptor (`prefetcher/prefetcher/device/dram_prefetcher_program_factory.cpp:295-308`). `DramPrefetcherPipeSpecFactory` is Metal 2.0 (`dram_prefetcher_pipe_spec_factory.cpp:135-241`, `reader_dram_metal2.cpp:35` `ARCH_QUASAR`). It is exercised on Quasar by `tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_matmul_unified_worker_pipes.py`. |
| manual_seed | **YES** (likely) | All four factories are Metal 2.0 KernelSpec. `api/compute/eltwise_unary/rand.h` has no arch guard, so Quasar rand support is unverified. **Not** `NO_KERNEL`: every factory launches reader + compute kernels that program the per-core PRNG. |

**Unported (cannot build for Quasar):**
- moe_grouped_topk, unified_routed_expert_moe, update_padded_kv_cache, dispatch, combine, dispatch_fabric2d, moe_gpt, moe_routing_remap;
- topk_router_gpt (DRAM-bank count);
- deepseek_moe_gate (kernel LLK);
- dram_prefetcher in its global_cb form;
- offset_cumsum as a multi-device op.

**Ported:** extract, insert, masked_bincount (8 cores), mhc_split_sinkhorn, post_combine_reduce, rotary_embedding_indexed, deepseek_moe_post_combine_tilize, manual_seed, and dram_prefetcher in its prefetcher_pipes form.

Test generators for the ported DP ops must call `ttnn.experimental.quasar.deepseek_prefill.<op>` on Quasar. The mainline DP factories for extract, insert, masked_bincount, mhc, offset_cumsum and post_combine_reduce are Gen1. The keys use the same factory names for both.

## Common rules

- **dtype.** No op here accepts MX in validate:
  - extract and insert list BF8/BF16;
  - dram_prefetcher lists Bfp4_b/Bfp8_b/Float16_b (`dram_prefetcher_device_operation.cpp:135`);
  - update_padded_kv_cache requires cache dtype == input dtype.

  So `shrink` maps BFLOAT8_B / BFLOAT4_B → **BFLOAT16** and notes it. dtype is never in a key: it only sets DFB/CB data formats. For moe_gpt (hard-coded Bfp4_b CB) and unified_routed_expert_moe (bf8-only), the BF16 replacement is only a placeholder, and the note says so.
- **TensorAccessor CT args.** Sharded vs interleaved accessors are distinct `if constexpr` code. Where a tensor's memory layout varies across records (the update_padded_kv_cache cache), the key carries it.
- **Single-device ops shrink to a 1x1 mesh.** These are extract, insert, masked_bincount, mhc, post_combine_reduce, moe_grouped_topk, deepseek_moe_gate, post_combine_tilize, topk_router_gpt and dram_prefetcher. Several are "multi-device-aware" without fabric: rotary_embedding_indexed, update_padded_kv_cache, moe_routing_remap and manual_seed read their mesh coordinate. These also shrink to 1x1, so sp_factor / tp_factor / EP become 1. The block-cyclic chip arithmetic is then degenerate, but it is runtime/common-arg only and not in the key.
- **MoE structure kept.** `experimental_per_chip` / `experts_per_chip` and `num_experts_per_tok` (top-k) are never shrunk. `num_routed_experts` becomes `experts_per_chip × dispatch_group_size'`, which is one dispatch group. **Tests must draw expert indices `< num_routed_experts'`**, and must build offsets / dispatch tables / histograms for that E. `shrink` writes the bound into `notes`.

## Per-op selection

### extract / insert (QDP)
| Property | Effect | Cite |
|---|---|---|
| — | One factory each (`ExtractProgramFactory`, `InsertProgramFactory`), pure tile-copy DM kernels, no defines. | `QDP extract/device/extract_device_operation.hpp` variant; `extract_program_factory.cpp:92-219` |
| dtype | DFB format only (BF8 or BF16 allowed). | `extract_device_operation.cpp:73-79` |
| local_expert_id, counts | Runtime (device-resident index tables). | `extract_types.hpp` |

Both ops use **every core of the device grid**. Each core takes a contiguous range of tile rows, and tail cores exit (`extract_program_factory.cpp:92-96`). So on the 2-node emulator they use 2 cores.

Shrink: global `[64,64]`, local `[32,64]`, `max_dispatched_tokens_per_expert = 32`. The start/counts/global_expert_idx_table records are `expr`. Generate them as UINT32 RM DRAM `[1,E]` / `[1,experts_per_chip]` with `start + ceil32(count) ≤ 64`.

### masked_bincount (QDP)
| Property | Effect | Cite |
|---|---|---|
| — | One factory, one reader kernel, fixed 8-core row. | `masked_bincount_program_factory.cpp:51-55,120` |
| tokens | Must be divisible by 8. Input is UINT16 TILE `[T, topk]` in one tile column; `topk ≤ 16`. | `masked_bincount_device_operation.cpp:14-63` |

**Forces 8 cores.** Shrink: T=128. The minimax record's `expert_mask` argument is recorded as `lit(32)`, which is an extraction error: it should be an INT32 RM `[1, ≥E]` dispatch table.

### mhc_split_sinkhorn (QDP)
| Property | Effect | Cite |
|---|---|---|
| mixes HEIGHT_SHARDED | `reader_mhc_split_sinkhorn_sharded.cpp` + `SHARDED_OUTPUTS` define; grid = shard grid. | `mhc_split_sinkhorn_program_factory.cpp:128-192` |
| interleaved | `split_work_to_cores` over token tiles. | `:225-235` |
| `MHC_MAX_CORES=1` env | Pins one core and is hashed. | `mhc_split_sinkhorn_device_operation.cpp:115` |

Validate: mixes and consts are FLOAT32 TILE; consts must be **exactly 8 tiles** (`:29`). The extracted `consts [1,1,1,24]` is wrong, and `shrink` fixes it to `[8,32,32]`. Shrink: T=64, which is 2 cores.

### offset_cumsum (composite; QDP)
`reshape([1,E])` → `ttnn::all_gather(dim 0, cluster_axis, num_links)` → quasar `to_layout(ROW_MAJOR)` → prim `OffsetCumsumProgramFactory` on core (0,0) (`QDP offset_cumsum/offset_cumsum.cpp:20-45`, `device/offset_cumsum_program_factory.cpp:83`). The key is `("composite:…", <ccl.kernel_key of the synthetic all_gather>)`.

Shrink takes the smallest axis extent with the same all_gather sub-key, using ccl ring classes. On galaxy SKUs the all_gather is a wrapped Ring, so the minimum is **4 devices**; on a Linear axis it is 3 (line3+) or 2. The histogram input is `expr` in the extracts. Its length is parsed from the text ("[1,128]" / "128 experts"); `gemma4` stays UNRESOLVED.

### post_combine_reduce (QDP)
| Property | Effect | Cite |
|---|---|---|
| `indices` + `expert_dispatch_table` given | `USE_DISPATCH_TABLE_SKIP` (compute + writer) | `post_combine_reduce_program_factory.cpp:55,171`; `kernels/*_compute.cpp:28-136` |
| weights rank == combine rank − 1 | `WEIGHTS_PER_TOKEN` | `:126,200`; writer `:38-179` |
| `combine_row_index` | `ROW_INDEXED`, with the logical combine shape from the row index | `:60,208`; reader `:39-98` |

Validate: emb_dim % 32 == 0 and ≤ 8 DFB tiles; tokens % 32 == 0 (`:84-101`). Cores = min(tokens/32, grid). Shrink: 64 tokens (2 cores), emb_dim 64, expert dim kept. The `row_indexed` form is reported UNRESOLVED, since no record uses it.

### rotary_embedding_indexed (DP == QDP, Metal 2.0)
| Property | Effect | Cite |
|---|---|---|
| — | `MeshWorkloadFactory` (single). | `QDP …/rotary_embedding_indexed_device_operation.cpp:229-232` |
| `num_rows_per_core > 8 \|\| freq_per_head` (`cos.shape[1] == n_heads`) | `RELOAD_IMPL` | `:466-493,596` |
| `row_major_output` | `ROW_MAJOR_OUTPUT` | `:596` |
| `kv_actual_global` as a tensor (trace-safe overload) | `HAS_METADATA` | `:599`; `rotary_embedding_indexed.cpp` 2nd overload |
| input width > rotary_dim, or concat_prefix | Writer `if constexpr (copy_tiles > 0)` | `writer_rotary_embedding_indexed.cpp:80` |
| fabric available | `chip_lookup` CT + whole-mesh program. This is environment, not record, so it is not keyed. | `:459,860-871` |

`num_rows_per_core` depends on the grid. The key evaluates it on the **Quasar 8x4 grid**. Shrink: `[1,2,32,64]`, or `[1,1,32,64]` when `freq_per_head` (n_heads == cos heads == 1) → 2 or 1 cores. cos/sin seq = input seq; 1x1 mesh; kv_actual_global=0.

### update_padded_kv_cache (DP; Gen1)
| Property | Effect | Cite |
|---|---|---|
| — | `MeshWorkloadFactory` | `update_padded_kv_cache_device_operation.cpp:418-421` |
| slot_idx / kv_actual_global as tensors | `HasMeta` CT (reader/writer template) | `:588`; reader `:216`, writer `:223` |
| valid_global | `HasValid` CT | `:589`; writer `:224` |
| rope / scales (+ tiled rope) | `HasRope` / `HasScaled` / `TiledRope` CTs | `:605-607` |
| cache ROW_MAJOR | page = row (`writer_tile_height=1`) | `:608,637-643` |
| `input_row_offset` / `input_rows` window | `INPUT_ROW_STRIDE_T` define | `:854-858` |
| cache ND_SHARDED vs interleaved | TensorAccessor CT | — |

Collapsed: `tp_axis` (only `tp_factor`, numeric), `num_layers`/`layer_idx`, `slot_idx`, cache size. `INPUT_SHARDED` (`reader:81`) is never defined: dead code.

The 30 minimax records collapse to 2 keys (HasMeta or not). Shrink: input seq 32, cache seq 64 ND_SHARDED over **2 DRAM banks** (`grid [[0,0,1,0]]`; Quasar tt-sim has 2 DRAM channels), 1x1 mesh.

### moe_grouped_topk (DP; Gen1)
| Property | Effect | Cite |
|---|---|---|
| `n_groups == 1` vs 8 | Compute / writer `if constexpr (n_groups == 1)`. The grouped path is validated for exactly 256 experts / 8 groups / topk_groups 4 / 8 activated. | `moe_grouped_topk.cpp:72`; writer `:373-382`; validate `moe_grouped_topk_device_operation.cpp:80-112` |
| `stable_sort` | Named CT → `if constexpr` comparator | `program_factory.cpp:261`; `moe_gate_common_compute.hpp:280-493` |
| `score_func` (sigmoid / sqrtsoftplus) | Named CT | `:262`; `moe_gate_common_compute.hpp:119-151` |
| `weights_layout` ROW_MAJOR | writer `row_major_weights` | writer `:436` |
| `biased_scores` | `dump_biased_scores` | writer `:466` |
| `padding_config` | **Runtime** (address != 0), so not keyed | writer `:333-351` |

Shrink: 64 tokens (2 cores); experts kept.

### unified_routed_expert_moe (DP; Gen1, bf8-only)
The key is `x layout (RM bf16 vs TILE bf8) | activation define (SWIGLU_OAI / SITU_GLU / CLAMPED_SILU_GLU / silu) | FUSE_BIAS | OUT_ROW_MAJOR | x_row_index | WEIGHTS_TILE_TRANSPOSED` (`unified_routed_expert_ffn_program_factory.cpp:1016-1236`). The only record has `expr` for x and the activation, so its key is UNRESOLVED. Shrink is not attempted.

### dispatch / combine (DP; Gen1 + fabric)
| Property | Effect | Cite |
|---|---|---|
| singleton axis && dispatch_group_size==1 | **local_only**: num_links=0, no fabric defines, Linear. The only single-device form; it requires `num_routed_experts == experts_per_chip`. | `dispatch/dispatch.cpp:41-66`; `dispatch_program_factory.cpp:168-178`; same in `combine.cpp`, `combine_program_factory.cpp:159-170` |
| input layout | dispatch `ROW_MAJOR_INPUT` (no compute) vs TILE (untilize compute); combine `IS_TILE_LAYOUT` | `dispatch_program_factory.cpp:151,907-945`; `combine_program_factory.cpp:144,654,906,1005` |
| cluster_axis set | `AXIS` define | `:706-708`; combine `:648-649` |
| usable topology + ring size | `is_1d_topology<topology>` `if constexpr`, `DIRECTIONS`. The ring class follows ccl (`line2` / `line3+` / `ring_even` …). | `reader_worker_dispatch.cpp:419`; `reader_combine.cpp:348` |
| fabric 1D && hops ≤ 16 | `SPARSE_MCAST_DISPATCH` | `dispatch_program_factory.cpp:446-454,712` |
| fabric 2D | `FABRIC_2D` | `writer_sender_dispatch.cpp:195`; `writer_combine.cpp:170` |
| padding_config / fp8_scaled_input / fp8_output | `HAS_PADDING_CONFIG` / `FP8_SCALED` / fp32-dest compute | `:893-972` |
| init_zeros (default True) / use_fp8_combine | `INIT_ZEROS` / fp32 dest | `combine_program_factory.cpp:653,918,1111` |

**Minimum mesh** (along cluster_axis, other axis → 1):

| Topology | Devices |
|---|---|
| Linear, line2 | 1x2 |
| Linear, line3+ | 1x3 (gpt-oss 4x8 axis 0 → `[3,1]`; minimax 8x4 → `[3,1]`) |
| Ring (wrapped) | 1x4 |
| local_only | 1x1 (WH/BH only) |

Shrink:
- 32 tokens per chip;
- hidden 64;
- `dispatch_group_size` = new axis extent;
- `num_routed_experts = experts_per_chip × group`;
- buffer rows `= ceil32(32·n'·min(k, epc) + 32·epc)`;
- num_links 1.

**Expert indices must be < `num_routed_experts'`.**

### dispatch_fabric2d (DP; Gen1)
Ring/Torus is mandatory (`dispatch_fabric2d.cpp:26-33`). Validate requires the axis extent to be **even and ≥ 4**, `num_routed_experts % 16 == 0`, and a closing link (`device_operation.cpp:140-177`). **Minimum mesh: 4 devices, wrap-wired.** The gemma record is fully `expr`, so its key is UNRESOLVED. Its recorded `Linear` topology would be rejected.

### deepseek_moe_gate
One factory, `DeepseekMoeGateProgramFactory` (KernelSpec, `deepseek_moe_gate_program_descriptor_builder.cpp:123-231`). The key also carries `enable_sigmoid`, a named CT (`:231`).

Validate (`deepseek_moe_gate_device_operation.cpp:41-99`):
- BF16 / UINT16 inputs;
- all tensors sharded;
- 256 elements per shard (16x16);
- shard `[32,32]`.

Cores = the input shard grid (one token per core). Shrink: batch 2 → 2 cores.

### deepseek_moe_post_combine_tilize
One factory. Validate (`…_device_operation.cpp:36-84`):
- input RM BF16 interleaved;
- output ND_SHARDED L1;
- shard height 32;
- one shard per core.

Shard orientation only reorders cores (`program_factory.cpp:169-171`), so all 8 deepseek records → **1 key**. Shrink: `[1,1,32,64]` with `[32,32]` shards → 2 cores.

### moe_gpt (Gen1)
`MoEGPTMeshWorkloadFactory`, with `TILIZE_FUSED` always set (`moe_gpt_device_operation.cpp:13-15`, `program_factory.cpp:240`). It uses no fabric: the "A2A ring" runs among the DRAM-bank matmul cores of one chip. cluster_axis only feeds the expert-mapping lookup.

**Only experts_per_device shrinks** (w dim 2 4 -> 1, expert_mapping experts = num_devices): it is a loop count /
array size (`dm0.cpp:174-259`, `tilize_reader.cpp:321`). K_TILES=90 (+1 bias = 2912 rows), NUM_CORES=12, the 4*TILE
width and the per-core group tables are hard-coded (`kernels/moe_gpt_ring_common.h:28-131`), so w0_w1 stays
[12,1,1,4,2912,128] (17.9M elements). **Otherwise cannot shrink.** w0_w1/w2 dim0 must equal the number of DRAM-bank cores (12 on WH). Weights come pre-packed by `create_fused_moe_gpt_config`. It also needs 2 tilize cores plus a `COMBINE_W×COMBINE_H` combine block that avoids the matmul cores (`:145-175,489-530`). **It needs far more than 2 cores.**

### topk_router_gpt (Metal 2.0 host)
One factory. Validate (`…_device_operation.cpp:23-69`):
- `num_experts == 128`;
- `B ≤ 32` (one tile row);
- `k ≤ 32`;
- hidden % 32 == 0.

Cores are the DRAM-bank-aligned workers. `cores_per_group = 3` if there are ≥ 12 (WH), else 2 (BH). This is a structural difference (2 vs 1 senders), so the key carries it by arch. **It needs ≥ 8 such cores**, so it **cannot run on Quasar** (2 DRAM channels), and it cannot be shrunk below 8 (BH) / 12 (WH) cores. Shapes are kept.

### moe_routing_remap (Gen1)
`SingleCore` on (0,0). `expert_parallel_size` must equal the cluster-axis extent (`moe_routing_remap_device_operation.cpp:61-70`). Shrink: 1x1 mesh, EP=1, `[1,32]` weights.

### dram_prefetcher
| Property | Effect | Cite |
|---|---|---|
| `global_cb` given | `DramPrefetcherProgramFactory` (Gen1) | `dram_prefetcher_device_operation.cpp:14-20` |
| `prefetcher_pipes` given | `DramPrefetcherPipeSpecFactory` (Metal 2.0, Quasar route) | same |
| `enable_performance_mode` | `skip_ptr_update` CT (`if constexpr`) | `dram_prefetcher_program_factory.cpp:266,279`; `writer_l1.cpp:74`; `pipe_spec_factory.cpp:157` |
| num tensors / num_layers / dtypes | Numeric CT/RT; collapsed | — |

All 7 llama-galaxy records → `(DramPrefetcherProgramFactory, counted)`.

**Minimum setup.** Validate: `dram_prefetcher_device_operation.cpp:80-160`; capacity: `:51-77`.
- **Weights.** Each weight is TILE, WIDTH_SHARDED in **DRAM**. Readers = number of shard-grid cores = DRAM banks used (`program_factory.cpp:45`). Each shard's width in tiles must divide evenly by the receivers per sender.
- **Address table.** The last tensor is a UINT32 ROW_MAJOR tensor, HEIGHT_SHARDED in **L1** on the reader (sender) cores. Each row is `[num_layers × num_tensors]` addresses.
- **global_cb form (models).**
  - Create with `ttnn.create_global_circular_buffer(device, [(sender_core, CoreRangeSet(receivers))…], size)`. There must be ≥ num_readers sender entries, each with the same receiver count R (`program_factory.cpp:92-125`).
  - `size ≥ max_block/R × num_blocks` and `≥ 3 × max_block` (`kDramPrefetcherStagingBlocks = 3`, `program_factory.hpp:80`).
  - Sub-devices: `prefetcher_sub_device = SubDevice([senders])`, `worker_sub_device = SubDevice([receivers])`, then `create_sub_device_manager([…], 0)` and `load_sub_device_manager`.
  - Run `ttnn.dram_prefetcher(...)`, then `set_sub_device_stall_group([worker_id])`.
  - Consumers (`ttnn.matmul(..., global_cb=…)`) must drain every block, otherwise the prefetcher stalls on CB credits (`tests/ttnn/unit_tests/operations/prefetcher_common.py:285-544`).
- **Smallest case.** 1 DRAM bank, 1 sender + 1 receiver = **2 cores**, `[64,64]` weights, 1 layer, global CB 32 KB. `shrink` writes this into `record["prefetch_setup"]`.
- **Quasar route.** Same weights and addresses, but with `prefetcher_pipes` instead of `global_cb`, consumed by `ttnn.experimental.quasar.matmul(..., prefetcher_pipes=pipes)`. Sub-device managers need fast dispatch. See `_MinimalLayout` in `tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_matmul_unified_worker_pipes.py:127-140`: "one sender feeding the cores of row 0 from one DRAM bank … fits Quasar's grids". The key for that form is `(DramPrefetcherPipeSpecFactory, …)`, which differs from the models' key.

### manual_seed (Metal 2.0)
`select_program_factory` (`reduction/manual_seed/device/manual_seed_operation.cpp:22-48`):

| Inputs | Factory |
|---|---|
| scalar seed only | SingleSeedToAllCores |
| scalar seed + scalar user_id | SingleSeedSingleCore |
| scalar seed + user_ids tensor | SingleSeedSetCores |
| seeds tensor + user_ids tensor | SetSeedsSetCores |

It runs on the whole compute grid, or on `sub_core_grids` (`program_factory.cpp:22-40`). At most 32 users (one tile, `:149-155`). `sub_core_grids` is placement only, so it is not keyed. Shrink: 2 users, `sub_core_grids=[[0,0,1,0]]`, 1x1 mesh; user ids must be < 2.

## Ops forcing more than 2 cores / devices
| Op | Requirement |
|---|---|
| masked_bincount | 8 cores (fixed row) |
| moe_gpt | 12 DRAM-bank cores + 2 tilize + combine block |
| topk_router_gpt | ≥ 8 DRAM-bank cores |
| dispatch / combine | ≥ 2 devices (≥ 3 for line3+, 4 for Ring) unless local_only. Worker cores = links × workers_per_sender + senders (`dispatch_program_factory.cpp:201`) |
| dispatch_fabric2d | 4 wrap-wired devices |
| offset_cumsum | 4 devices on galaxy (wrapped all_gather ring), else 2–3 |
| extract / insert / post_combine_tilize / grouped_topk / mhc / rope / post_combine_reduce / prefetcher / manual_seed / moe_gate | 1–2 cores after shrink; extract/insert run kernels on every grid core, with idle cores exiting |

## Not modelled / assumptions
- **Wrap-wiring per SKU** comes from `ccl._wires`; this is a guess.
- **`chip_lookup`** (rope / kv cache: whole-mesh program when fabric routing tables exist) depends on the environment, so it is not keyed.
- **topk_router_gpt.** Its hidden K-split constraints were not read, so shapes are kept.
- **unified_routed_expert_moe and dispatch_fabric2d.** These are keyed but stay UNRESOLVED for the extracted records.
- **Generators must materialize the `expr` index tensors** (start/counts/offsets/dispatch tables/histograms) for the shrunk E and tokens.
