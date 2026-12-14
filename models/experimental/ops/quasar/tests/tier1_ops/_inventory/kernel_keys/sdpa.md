# Kernel keys: SDPA family + attention helpers (`kernel_keys/sdpa.py`)

Static analysis only. All paths are relative to `ttnn/cpp/ttnn/operations/`. `QSDPA` = `experimental/quasar/transformer/sdpa/device/`,
`QDEC` = `experimental/quasar/transformer/sdpa_decode/device/`.

**Granularity rule.** A property is in a key only if it changes the factory, a kernel source, a define, or a CT arg that gates
`if constexpr` / `#if`. Numeric differences collapse: chunk counts, per-core work, partial last core, loop trip counts.
Removed in the audit:
- SDPA: `kchunks>1`, `qbuf` (`q_buffer_factor` only sizes a DFB), unicast-vs-none KV chain (runtime args only), MLA-with-V (`use_mla`/`vDHt` are numeric constexprs).
- Decode: heads/core, share_cache, sub_core_grids, geometry override (numeric or runtime).
- Helpers: `nlp_concat_heads` head_parallel (only a numeric RTA multiplier, `program_factory.cpp:62,266`); paged-update share_cache / input dtype; paged-fused index/page-table sharded (a borrowed DFB, with no define).

**Target grid.** Every decision that reads the *device* grid (not a program-config grid) is evaluated for the tt-sim default
8x4 grid and tagged `@8x4` in the key. The 2-node emulator can flip those (head-parallel splits, rotary reload). When a record
has no `program_config`, SDPA / decode default to the whole device grid, so `shrink()` adds an explicit `SDPAProgramConfig`
with a small grid and notes it.

**Dtypes (shrink rule).** BFLOAT8_B / BFLOAT4_B become `MXFP8_E4M3` only where Quasar's `validate()` accepts MX:
the **cache** tensor of `paged_update_cache` (`experimental/paged_cache/device/update_cache/paged_update_cache_device_operation.cpp:47-52`)
and both caches of `paged_fused_update_cache` (`.../fused_update_cache/paged_fused_update_cache_device_operation.cpp:68-73`). Their update
inputs must be FLOAT32/BFLOAT16 (`:324` / `:240`). Every other op here rejects MX, so it gets BFLOAT16 and a note:
- quasar decode allows only BFLOAT16 on Quasar (`QDEC sdpa_decode_device_operation.cpp:40-44`);
- quasar prefill allows BF16/BFP8/BFP4 (`QSDPA sdpa_device_operation.cpp:40,151,397`);
- paged_fill_cache allows FP32/BF16/BFP8/BFP4 (`paged_fill_cache_device_operation.cpp:36`).

No shrunk record keeps a block-float dtype. If BFLOAT16 changes the key, the record still gets BFLOAT16, with
`shrunk["key_changed_by_dtype"]=True` and a note. This happens only with decode `use_half_tile`, which needs a BF16 Q. Dtype appears in a key only where it selects a path: fp32 cache/dest, decode half-tile,
sparse FP8, and the element size of `nlp_create_qkv_heads_decode`.

## 1. `scaled_dot_product_attention` / `chunked_scaled_dot_product_attention` / `flash_mla_prefill` / `chunked_flash_mla_prefill`

On Quasar these route to the **Quasar copy** (`ttnn.experimental.quasar.transformer.*`), which has one factory,
`SDPAProgramFactory` (`QSDPA sdpa_device_operation.hpp:25-32`). The kernels are always `QSDPA kernels/{dataflow/reader_interleaved,
dataflow/writer_interleaved,compute/sdpa}.cpp`. The paths below are compile-time args and defines.

| key element | rule | cite |
|---|---|---|
| causal | `is_causal` (python default **True**); chunked variants are always causal | `QSDPA sdpa_program_factory.cpp:211`; `../sdpa.cpp:107` |
| mask / bcastB / bcastH | `attn_mask` present; `mask.shape[0]==1`, `mask.shape[1]==1` (reader CT args) | `:302-304`, CT `:1345-1347` |
| padmask | `!causal && (pad(Sk,kc)!=Sk \|\| pad(Sq,qc)!=Sq) && !windowed` → `use_padded_mask` | `:296,310` |
| chunked legacy / flex | scalar `chunk_start_idx` vs `chunk_start_idx_tensor` (define `FLEXIBLE_CHUNKED`) | `:256-258`, `:1562,1633` |
| sliding | `sliding_window_size != 0` | `:422` |
| sink | `attention_sink` → `USE_ATTENTION_SINK`; also turns off `merge_sum` | `:370,708,1623` |
| V=absent | MLA with no V tensor (`mla_kv_overlap`, V read from K; no V binding). MLA with V is keyed like dense SDPA. | `:215-216` |
| windowed / offT | `cu_window_seqlens` (+ `windowed_q_token_offset_tensor`) → `USE_WINDOWED_*` | `:199,1442-1460,1538-1556` |
| exp_approx | `program_config.exp_approx_mode`, default **True** → define `EXP_APPROX_MODE` | `:103-108,588` |
| kv_mcast | CT `mcast_enabled` (`if constexpr`, `kernels/dataflow/reader_interleaved.cpp:159,607,700`). It is set only when every KV-forwarding chain (`!causal && !chunked && !sliding && !windowed`, a (b,h) split over ≥2 cores) is on one row, has no gaps, and has the same q-chunk count per core. Unicast chains use runtime args only, so they collapse with "no chain". Modeled by simulating the work split. | `:856-1324,1358` |

Quasar-specific behaviour:
- `use_streaming_compute` is forced off on Quasar (`:419-420`).
- fp32 dest is forced off (`:366-368`, `:1698-1701`).
- The mask DFB is Float16_b (`:73`).
- Chunked prefill in the Quasar copy drops `sliding_window_size` / `attention_sink` (`../sdpa.cpp:86-124`), and the mainline-only
  `output_concat_heads` / `attn_mask_block_map` are absent. Records using them get an extra key tag.
- The wrapper multiplies the mask by `1/scale` with `ttnn.multiply` before the device op (`../sdpa.cpp:52-59`). That is one extra eltwise launch.
- The padmask, bcastB/H, causal, chunked, sliding and sink flags are all `if constexpr` CT args or defines (`reader_interleaved.cpp:368-369,481,500`, `compute/sdpa.cpp:181,213,234`, `compute_common.hpp:2164`).
- Not in the key: number of K/Q chunks, Q double-buffering, GQA ratio (runtime indexing), chunk sizes beyond the above, DH, Sq/Sk sizes, `q_chunk/k_chunk` granularity defines (numeric).

How `shrink()` works: it searches grid {1x1, 2x1, 2x2, ...} × NQH × (qc,kc) × seq, using B=1 (2 if the mask has full batch). It returns the
first candidate with an identical key. Chunked records get an 8-block page table (multiple of 8 for the flexible stick-size check,
`:162`). Legacy `chunk_start_idx` stays a multiple of lcm(qc,kc) (`QSDPA sdpa_device_operation.cpp:337-351`).
**More than 2 cores is needed for** `kv_fwd=mcast` with a full-head mask (NQH≥2 means each head needs ≥2 cores in a row, so 2x2 or 4x1).

## 2. `joint_scaled_dot_product_attention` (Quasar copy)

The only factory is `JointSDPAProgramFactory` (`QSDPA joint_sdpa_device_operation.hpp:26-33`). The key is `use_joint_mask =
pad(N,kc)!=N || pad(L,kc)!=L` (`joint_sdpa_program_factory.cpp:97`, which gives define `USE_JOINT_MASK` at `:405-406`) plus `exp_approx` (`:139`).
`joint_strategy` must be "rear". `shrink()` uses B=1, NH=1, a 2x1 grid, and N/L of 32-64.

## 3. Decode: `scaled_dot_product_attention_decode`, `paged_scaled_dot_product_attention_decode`, `(paged_)flash_multi_latent_attention_decode`

The Quasar copy has one factory, `SdpaDecodeProgramFactory` (`QDEC sdpa_decode_device_operation.hpp:99-106`). The kernels are
`reader_decode_all.cpp`, `writer_decode_all.cpp` and `sdpa_flash_decode.cpp`. Defines are set at `QDEC sdpa_decode_program_factory.cpp:1000-1037`.

| key element | rule |
|---|---|
| causal / paged / mask / sink | `IS_CAUSAL`, `IS_PAGED_ATTENTION`, `USE_ATTENTION_MASK`, `USE_ATTENTION_SINK` (`:79-85,1002-1005`) |
| curposT(sh) / curposL | `cur_pos_tensor` present (and sharded) vs. the `cur_pos` list (`USE_CUR_POS_TENSOR`, `IS_CUR_POS_TENSOR_SHARDED`) |
| ptSh | sharded page table (`IS_PAGE_TABLE_SHARDED`) |
| tilizeQ / qSh / outSh | Q ROW_MAJOR (`TILIZE_Q`), Q HEIGHT_SHARDED, output sharded (`IS_OUT_SHARDED`) |
| sliding / blockpad | `SLIDING_WINDOW`; `HAS_BLOCK_PADDING` when the paged block size is < 32 (`:121-134`) |
| reuseK | `REUSE_K` when V is None (MLA) (`:537,1011`) |
| qlocal / kmcast | MLA sharded-Q replication (`Q_LOCALLY_AVAILABLE`, `:142-170`); column-major groups enable K mcast (`use_k_mcast`, `:268`) |
| dynchunk | `k_chunk_size==0` gives `DYNAMIC_CHUNK_SIZE` (`:1033`). Paged-MLA defaults to 0. Paged-non-MLA default config is grid=device, k_chunk 32, `max_cores_per_head_batch`=1 (`../sdpa_decode.cpp:121-139`). Unpaged uses `get_chunk_size(S)` (`:60`). |
| halftile | `is_causal && num_q_heads<=16 && Q bf16` (`:461`): 16x32 tiles, `if constexpr` at `kernels/dataflow/dataflow_common.hpp:536` |
| intermed_out | `num_cores_per_head>1` → define `HAS_INTERMED_OUT` (`:443,1015`, `writer_decode_all.cpp:86`). Heads per core is numeric and collapses. |
| kmcast | CT `use_k_mcast` → `if constexpr (use_mcast)` (`dataflow_common.hpp:621`) |
| capacity | `cache_position_modulo` → CT `capacity_t>0`, `if constexpr` (`sdpa_dataflow_common.hpp:66`) |
| exp_approx | default True (`:229`) |

Constraint: `num_cores >= B` (`:196`). `shrink()` uses B∈{1,2}, nkv small, and S∈{64..512}. Then it picks the smallest grid/`max_cores_per_head_batch`
that keeps `intermed_out` unchanged. Without tree reduction this is 1 core; with it, 2 cores. Not shrunk (kept, with a note):
`sub_core_grids`, a sharded page table, a sharded cur_pos, and MLA with sharded Q (replication geometry). Mainline-only `spec_multi_pos_tiles` / `spec_pack_heads` do not
exist in the Quasar copy.

## 4. `sparse_sdpa`, `sparse_sdpa_msa` (mainline only — no Quasar port)

These are Gen1 `ProgramDescriptor`/CB programs, so they are likely not runnable on Quasar.
- `SparseSDPAProgramFactory` key: kv_format, attention_sink, block_cyclic, cache_batch_idx, kv/q dtype (FP8 tilizes to BFP8). See `sparse_sdpa_program_factory.cpp:96-142`.
- `SparseSDPAMsaProgramFactory` key: causal (`chunk_start_idx`), block_cyclic, `enable_kv_block_cache`, q FP8. See `sparse_sdpa_msa_device_operation.cpp:29,107,149,315`.

**Not modeled:** the split-K and KV-staging plan (`sparse_sdpa_program_factory.cpp:270-345`). It depends on the free L1 and the worker
core count. `shrink()` only reduces the query rows and notes this.

Ring / exp-ring joint SDPA and `sparse_ring_sdpa` are multi-device. They are keyed `(factory, "multi_device")` and handled by the CCL inventory.
A single-device run has no ring, so the closest single-device equivalent is `joint_scaled_dot_product_attention`.

## 5. Helper ops

| op | factory selection | key extras |
|---|---|---|
| `nlp_create_qkv_heads` / `nlp_create_q_heads_split` | sharded → `Sharded`; `runtime_rows` → `InterleavedRuntimeRows`; else `Interleaved` (`experimental/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_device_operation.cpp:380-389`). A sub-tile head_dim takes a row-major composite fallback (`../nlp_create_qkv_heads.cpp:215-236`). | kv tensor, kv_tied, `transpose_k_heads` (default **True**, adds the transpose_wh compute kernel, `program_factory.cpp:325-346`), q_head_split, `head_parallel = slots>1 && !transpose && seq_blocks < device_cores && (q_only \|\| (!kv && !split))` (`program_factory.cpp:50-54`) @8x4, fp32 |
| `nlp_create_qkv_heads_decode` | input sharded → `Sharded` or `ShardedSubcoregrid` (multi-range grid, or start ≠ (0,0)); else `Interleaved` (`.../nlp_create_qkv_heads_decode_device_operation.cpp:13-25`, `../nlp_create_qkv_heads_decode.cpp:29-32`) | interleaved: `USE_ALIGNED_PATH = dram && 16*elem < dram_align` (`interleaved_program_factory.cpp:82`). On Quasar the scratch is a Scratchpad (`:86`). Sharded: overlap_qk, batch_offset. Output on `memory_config` grid or the whole device; needs ≥B cores (2B if !overlap). |
| `nlp_concat_heads` | `runtime_rows && in/out interleaved` → RuntimeRows; else `NLPConcatHeadsProgramFactory` (`.../nlp_concat_heads_device_operation.cpp:14-26`) | in/out sharded (sharded reader source). head_parallel is NOT keyed: it only scales numeric RTAs (`program_factory.cpp:59-62,266`). |
| `concatenate_heads` | wrapper: sharded in + interleaved out → `to_memory_config` then the interleaved program (`transformer/concatenate_heads/concatenate_heads.cpp:36-46`) | as above |
| `nlp_concat_heads_decode` | input on sub-core-grids → Subcoregrids, else default (`.../nlp_concat_heads_decode_device_operation.cpp:14-20,133-140`) | input HEIGHT_SHARDED, one user per core; output WIDTH_SHARDED over `num_heads` cores (`:91-101`). `shrink()`: 2 users × 2 heads, so 2 cores. |
| `split_query_key_value_and_split_heads` | falcon7b backend → `NlpCreateQkvHeadsFalcon7BProgramFactory`; sharded → `CreateQKVHeadsProgramFactory`; else `nlp_create_qkv_heads` Interleaved (`transformer/split_query_key_value_and_split_heads/....cpp:105-245`) | transpose_key (default True), head_parallel@8x4 |
| `rotary_embedding_llama` | `is_decode_mode` → `MultiCoreSharded`; cos/sin or trans_mat HEIGHT_SHARDED → `MultiCorePrefillSharded`; else `MultiCore` (`.../rotary_embedding_llama_device_operation.cpp:17-29`) | MultiCore: `RELOAD_IMPL = rows_per_core>8 \|\| freq_per_head` (`multi_core_program_factory.cpp:69-113`), computed with device cores. PrefillSharded: plus cos_sin_sharded, `COS_SIN_SHARDED_RELOAD`, `TRANS_MAT_USE_GLOBAL_CB` (`prefill_sharded_program_factory.cpp:107-143,227-233`). The fast path needs a shard grid covering **all** device cores, so it is **not shrunk** (32 cores on sim). |
| `rotary_embedding_llama_fused_qk` | only `RotaryEmbeddingLlamaFusedQKProgramFactory` | `row_major_QK` (`../rotary_embedding_llama_fused_qk.cpp:26`). Q and K must sit on disjoint grids, with cos/sin batch = 2B. `shrink()`: B=1, so 2 cores. |
| `rotary_embedding_hf` | `is_decode_mode` → `MultiCoreSharded` else `MultiCore` (`.../rotary_embedding_hf_device_operation.cpp:16-22`) | in/out sharded (`OUT_SHARDED`) |
| `rotary_embedding` | only `RotaryEmbeddingProgramFactory`. head_dim==32 → single-tile artifacts, else multi-tile (`program_factory.cpp:1196-1199`) | `token_index` → `DECODE_MODE`; in/out sharded |
| `paged_update_cache` | `mesh_coords` → MeshWorkload else `PagedUpdateCacheProgramFactory` (`.../paged_update_cache_device_operation.cpp:17-24`) | `USE_INDEX_TENSOR`, `IS_PAGED_CACHE`, `PAGE_TABLE_ENTRY_UINT16` (`program_factory.cpp:294-304`), fp32 cache (UnpackToDest mode, `:487`). Input HEIGHT_SHARDED, one user per core. `shrink()`: 2 users. Cache → MXFP8_E4M3. |
| `paged_fused_update_cache` | TILE inputs → Tiled, ROW_MAJOR → RowMajor (× MeshWorkload) (`.../paged_fused_update_cache_device_operation.cpp:19-38`) | index/page-table present plus `INDEX_IS_DRAM` / `PAGE_TABLE_IS_DRAM`; `multi_row` (`rows_per_user>1`, tiled: a different reader source). `shrink()`: 1 user, input1 on (0,0) and input2 on (1,0). Caches → MX. |
| `paged_fill_cache` | `mesh_coords` → MeshWorkload else `PagedFillCacheProgramFactory` (`.../paged_fill_cache_device_operation.cpp:17-24`) | `USE_BATCH_IDX_TENSOR`, `USE_VALID_SEQ_LEN` (`program_factory.cpp:361,388`). On Quasar the metadata scratch is a Scratchpad (`:226`). |
| `fill_cache` / `update_cache` | `FILL` → `FillCacheMultiCoreProgramFactory`, else `UpdateCacheMultiCoreProgramFactory` (`kv_cache/device/update_cache_device_operation.cpp:12-18`) | `INPUT_SHARDED` (`fill:178`, `update:277`), fp32 cache |

## Cases where shrinking is impossible or skipped (the record is returned with a note)

- `rotary_embedding_llama` with sharded cos/sin (PrefillSharded). The fast path requires `shard_grid.num_cores == device cores` (32 on sim).
- Decode with `sub_core_grids`, a sharded page_table or cur_pos, or MLA with sharded Q. Also `nlp_concat_heads_decode` / `nlp_create_qkv_heads_decode`
  on sub-core-grids, `nlp_create_qkv_heads` Sharded, `split_qkv` sharded (`create_qkv_heads`), and sharded rotary_hf / rotary / kv_cache inputs.
  These are kept because their shard geometry is tied to per-head or per-user core counts that were not re-derived.
- Multi-device ring ops.
- SDPA `kv_fwd=mcast` with a full-head mask needs 4 cores (2x2).
- Device-grid-dependent `@8x4` decisions (head_parallel, rotary reload) can flip on the 2-node emulator. Large-seq shrinks of 1024-10240
  rows are emitted only where needed to keep the non-head-parallel or reload path on 8x4.

## Shrink-size notes (largest-tensor pass)
- sparse_sdpa: H -> 32 only when Sqt = H/32 was already <= 4; TOPK -> 2*k_chunk (n_chunks > 1 kept, or 1 kept);
  S >= 32 (2S > 32 cores keeps the whole-token plan); kv T -> max(TOPK, 64) for BF16/FP8 dense caches
  (index values must be < T; scaled-FP8 staging and block-cyclic caches keep T). [1,1,32768,512] -> q [1,32,32,512].
- rotary_embedding_llama (interleaved): candidates searched smallest-first; the "reload" side (rows > 8 on 8x4)
  is reached with 9 heads x S=288 (166K) instead of 2 x 9216.
- split_query_key_value_and_split_heads (interleaved): 1 Q head (+1 KV head) with head_dim kept; S >= 1024 still
  needed for seq_parallel when transpose_key=False ([1,2048,2304] -> [1,1024,384]).
- paged_update_cache: input shard given symbolically ("... default") or interleaved -> kept as recorded (decode-sized);
  `_max_extent_ok` tolerates non-dict shards (was TypeError).
