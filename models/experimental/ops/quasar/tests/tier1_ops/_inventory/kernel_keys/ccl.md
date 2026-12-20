# CCL / multi-device kernel keys

`ccl.py` exposes `OPS`, `kernel_key(record)` and `shrink(record)` for the multi-device ops of the tier-1
inventory. Run `python ccl.py` to execute the self-check (realistic galaxy / T3K / QB2 / DiT / MoE records;
asserts `kernel_key(shrink(r)) == kernel_key(r)`).

This is a static analysis (code reading only, nothing built or run). Paths are relative to
`ttnn/cpp/ttnn/operations/` unless noted.

## Common rules (apply to every op)

| Property | How it is decided | Where |
|---|---|---|
| Effective topology | `get_usable_topology`: Ring/Torus is kept only when the axis is wrap-wired. Otherwise Ring becomes Linear and Torus becomes Mesh. | `ccl/ccl_common.cpp:227-250` |
| Wrap-wired axis | Needs axis size > 2 (`is_genuine_torus_dim`) and every line's last→first pair to be neighbours. | `ccl_common.cpp:175-195`, `tt_metal/api/tt-metalium/experimental/fabric/fabric_types.hpp:80` |
| `ttnn.all_gather` topology | Taken from the fabric config (`FABRIC_1D_RING` / `2D_TORUS_*`), not from the `topology=` arg, which is deprecated and ignored. | `ccl_common.cpp:197-220`, `ccl/all_gather/all_gather.cpp:108-128` |
| ring_size | Mesh extent along `cluster_axis`; all devices when the axis is None. | `ccl_common.cpp:252-267` |
| Worker-mux define (`USE_WORKER_MUX`) | Switched off when the per-link data is ≤ 4 KB, or when `num_workers_per_link==1`. | AG: `experimental/ccl/all_gather_async/device/all_gather_async_default_program_factory.cpp:42-90,332`; RS: `experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.cpp:50-100`, `reduce_scatter_minimal_async_program.cpp:604-618,812` |

How `ccl.py` models these:
- **Which axes wrap (`_wires`).** `ccl["wraps"]` overrides everything. Without it, `ccl.py` guesses from the SKU:
  - galaxy / `bh_sc*`: both axes wrap (6U torus);
  - `wh_llmbox` (T3K): only the 1x8 / 8x1 view wraps; a 2x4 view does **not**;
  - `bh_quietbox_2`: only the 1x4 / 4x1 view wraps.
  - **This is an assumption.** Set `ccl["wraps"]` in the extract when it is known.
- **Ring-size class (`_rclass`).** `ring2`, `ring_even`, `ring_odd`, `line2`, `line3+`. Ops that need an even line use `line_even` / `line_odd` instead.
- **Mesh shrinking.** Each class shrinks to its smallest member: ring_even→4, ring_odd→3, line3+→3, line2→2. If that size fails a divisibility check, `shrink` tries the next larger size in the same class.
- **Number of devices.** `n==2` is always kept apart from `n>=3`:
  - a 2-device axis never wraps;
  - all_gather unicast relay reads the output only for a line ≥3 or a ring ≥4 (`all_gather_factory_common.hpp:67`);
  - the RS line factory's `sync_with_other_direction` only applies when there are middle chips (`reduce_scatter_minimal_async_program.cpp:1288-1470`).
- **num_links.** Not in any key: it only changes the number of worker cores and the bytes per link. Its effect on the byte gates is captured through the derived factory or mux decision. `shrink` caps num_links at 2. `exp_ring_joint` must still have exactly 2 (validate).
- **cluster_axis.** `shrink` keeps it. For an axis-collective the other mesh axis becomes 1: `[n,1]` for axis 0, `[1,n]` for axis 1.

## Key granularity (audit)

A property is in `kernel_key` **only** if it changes one of:
- the program factory or host path;
- a kernel source file;
- a compile-time `#if` / `if constexpr` gate;
- the minimum mesh / topology (ring class, axis, fabric dim, Ring vs Linear).

Runtime and numeric differences collapse: page and packet counts, worker counts, partial cores, persistent vs allocated output, NOC choice, core placement, `num_links`.

| Op | Kept (gate) | Collapsed |
|---|---|---|
| all_gather | factory (unicast/multicast/composite), `FABRIC_2D` (`multicast_writer.cpp:14,131`), topology, ring class, axis | gather dim, in/out sharding, persistent out, relay-reads-output, multi-link (all walk geometry / NOC). Unicast `use_mux` (`unicast_writer.cpp:70`) is constant: it is true whenever ≥2 workers/dir fit (`all_gather_unicast_factory.cpp:243-278`). |
| all_gather_async (Default) | `INPUT/OUTPUT_IS_SHARDED` (`minimal_default_reader.cpp:75,99`), `USE_WORKER_MUX` (`writer.cpp:51`), topology (`reader.cpp:163`), `reverse` (`reader.cpp:231`), exact gather dim (`reader.cpp:265`) | persistent output, worker count |
| RS ring/line | factory, dim0 sources, exact dim (`ring_..._reader.cpp:54`, `line_..._writer.cpp:324`), `runtime_rows` (`line writer:298`), line2 vs ≥3 (`if constexpr (!sync_with_other_direction)`, `line writer:81`), `*_IS_SHARDED`, `USE_WORKER_MUX` | worker count, chunks |
| RS direct | ring parity (`reduce_scatter_minimal_direct_compute.cpp:63`) | dim |
| all_reduce_async device op | one_shot (separate kernels), `fuse_residual` (`compute/reduction.cpp:36`), fp32_dest_acc | `use_noc1_only`, `use_optimal_ccl_for_llama` (NOC / placement) |
| AGMM | `FUSE_BIAS`, `FUSE_SWIGLU`, `TRANSPOSE_B`, `FUSE_TERNARY`, `FSDP_FUSED`, mcast, swiglu_last_chunk, `IS_LINEAR`, `FABRIC_2D` | chunks count, `force_transpose` grid, num_workers_per_link |
| MMRS / MMSRS / prefill | defines listed in the table below; prefill scatter_dim (block shape / resident operand) | program_config kind (only one is allowed), `use_column_major_ccl` (NOC), `using_persistent_buffers` |
| llama ops | `DEVICE_ORDER`, mode (fused second weight), exact n (validate) | `use_noc1_only` |
| MoE a2a | `AXIS` / `REPLICATE_GROUP_AXIS`, 1D/2D topology `if constexpr`, ring_completion, `DISPATCH_ALGORITHM`, `USE_MUX`, `SKIP_INIT_SEMAPHORE`, `locally_reduced`, combine host prefill (an extra `moreh_full` program) | `output_concat_dim`, `output_shard_dim`, given outputs |
| p2p / send-recv / neighbor_pad / mesh_partition | local vs remote, fabric dim, wrap route (needs 1x3); socket buffer / page split; pad dims / mode / t_front_pad; SliceOp layout / sharding | memory config, persistent output |
| ring SDPA family | joint mode, causal, balanced, cross, sliding, dynamic_n, split forwarding, topology | column-major CCL, num_links, rank |

Note: the gates for neighbor_pad `padding_mode`, send/recv socket/page-split and SAGMM `read_local_slice` come from the sub-agent reading (CT branches at the lines cited below). The `#if` line for each of them was not re-verified.

## Per-op selection and minimum mesh

| Op | Factory / path selection | Code-path keys in `kernel_key` | Min mesh per path | Fabric |
|---|---|---|---|---|
| `ttnn.all_gather` | **composite** when the gather dim is tile-padded, the output padded shape differs, or rows can't be cut on alignment (`ccl/all_gather/all_gather.cpp:20-125`). Otherwise `select_program_factory` (`device/all_gather_device_operation.cpp:253-361`) picks: true 2D (2D fabric, axis None, both axes >1) → **Multicast**; bent 2D axis or `1D_NEIGHBOR_EXCHANGE` → **Unicast**. **WH:** ring → Unicast if input ≥ links×48 KB (32 KB on 2D, n≥8); 2D line → Unicast if n≥8 and ≥2 MB; 1D line → Multicast. **BH:** busiest-link bytes ≥ 233 KB (ring) / 1.05 MB (line) → Unicast. **Other arch (QUASAR)** → always Multicast. | `FABRIC_2D` (multicast FabricApiType Mesh vs Linear, `multicast_factory.cpp:340`). Relay and multi-link are numeric, so they are collapsed. | Line: 1x2 (line2), 1x3 (line3+). Ring: 1x4. True 2D: 2x2. | 1D, 1D_RING; 2D for true-2D or 2D-line |
| `ttnn.experimental.all_gather_async` | `select_version` (`all_gather_async_device_operation.cpp:94-125`): **LlamaSharded** when the shapes, shards and core counts match one of 3 exact patterns (`composite_common.cpp:206-284`); **ViaBroadcast** (`use_broadcast=True`); **composite** when the input is ROW_MAJOR or the gather dim is tile-padded (`composite_common.cpp:286`, `all_gather_async.cpp:37,100`); otherwise **Default**. | `INPUT_IS_SHARDED`, `OUTPUT_IS_SHARDED`, `USE_WORKER_MUX`; `reverse_order`; exact gather dim; fused-op Linear is rejected (`default_pf.cpp:221`). | Same as above. LlamaSharded keeps the exact ring size, because the output shard is ring_size × the input shard. | 1D/2D |
| `ttnn.experimental.all_gather_async_reversed` | The same device op as `all_gather_async`, with `reverse_order=True`. It is the Default factory with `if constexpr (reverse)` (`minimal_default_reader.cpp:231`). The width must be a multiple of 32×n (`default_pf.cpp:129`; the key marks violations INVALID so `shrink` never produces one). LlamaSharded rejects reverse. | As for all_gather_async, with `reverse`. | 1x2 / 1x3 / 1x4 ring. | 1D |
| `ttnn.experimental.all_gather_concat` | Llama concat-heads fused gather. One factory; Linear/Ring neighbours (`all_gather_concat_program_factory.cpp:185-190`), plus a tilize compute kernel. Output cores must be divisible by ring_size (`:511`), so n is kept exactly. Validate needs a core grid of at least 3x3. | topology, exact n | Rx`n`, other axis → 1. | 1D |
| `ttnn.experimental.all_gather_matmul_async` | One factory. It is the all_gather_async default builder plus a fused matmul. The 2D-mcast vs 1D-mcast matmul helper is chosen by program_config kind (`all_gather_matmul_async_program_factory.cpp:78-106`). Linear + fused is rejected (`default_pf.cpp:221`). | mm2d/mm1d; topology; bias, activation; `INPUT/OUTPUT_IS_SHARDED`; `USE_WORKER_MUX` | Ring 1x4. | 1D |
| `ttnn.experimental.reduce_scatter_minimal_direct` | The direct factory, called explicitly. It needs a Ring/Torus axis and TILE (`reduce_scatter_minimal_direct_factory.cpp:58,249-256`). | ring parity (`compute.cpp:63`); `arrivals_in_cb` (`reader.cpp:154`, `writer.cpp:199`), true when staging is L1 HEIGHT_SHARDED, i.e. a per-core shard ≤ 640 KB (`op_device_operation.cpp:36-86`), **approximated as 2 × input bytes**; `needs_init_sync` (`writer.cpp:121`), false only when both persistent buffers are given (`factory.cpp:217`). The same two gates are in `ttnn.reduce_scatter`'s direct key. | Ring 1x4. | 1D, or a 2D torus axis |
| `ttnn.experimental.high_bw_all_gather` (+ `quasar.` copy) | Single factory `HighBwAllGatherFabricFactory`. The plan comes from `build_gather_plan` (`experimental/high_bw_all_gather/.../fabric_factory.cpp:356-490`): axis_line, axis_ring (Ring and n>2), snake (axis None, **needs 2D fabric**, `device_operation.cpp:548`), dual Hamiltonian (2D torus, both axes ≥3), 4x4 cylinder 3-cycle (links≥2). | Interleaved vs ND-sharded input (copy cores); input must be DRAM, output DRAM interleaved. | 1x2 line; 1x3 (wired) ring; 2x2 snake; 3x3 torus; exactly 4x4 cylinder. | 2D required for axis None |
| `ttnn.reduce_scatter` | With axis None on a 2D mesh it **loops once per axis** (`ccl/reduce_scatter/reduce_scatter.cpp:112-133`). **composite** when the input is ROW_MAJOR or the per-device output on the scatter dim is not tile-aligned (`composite_common.cpp:33-62`). **ReduceScatterMinimalDirect** when the axis is Ring/Torus, no tuning knob is passed, TILE, 1D axis, the page split divides evenly, and input ≤ 512 KB (`reduce_scatter.cpp:56-92`, `reduce_scatter_minimal_direct.cpp:47-101`). Otherwise `ReduceScatterProgram` → ring or line builder (`reduce_scatter_program_factory.cpp:71`). | dim0 vs other-dim kernels (`reduce_scatter_minimal_async_program.cpp:887-993,1574-1674`); exact dim; runtime_rows; `INPUT/INTERMEDIATE/OUTPUT_IS_SHARDED`; `USE_WORKER_MUX`. | Direct: 1x4 ring. Ring: 1x4 (even ring required, `program.cpp:592`). Line: 1x2 / 1x3. | 1D; 2D only with a torus axis |
| `ttnn.experimental.reduce_scatter_minimal_async` | composite as above (`reduce_scatter_minimal_async.cpp:59`). Topology Ring → **RingReduceScatterProgramFactory**, Linear → **Line…** (`..._op_device_operation.cpp:50-58`). Default topology is Ring. | Same defines as above. | Ring 1x4; line 1x2 / 1x3. | 1D |
| `ttnn.experimental.deepseek_moe_reduce_scatter` | One factory. Ring is **mandatory** (`deepseek_moe_reduce_scatter.cpp:31-38`). Validate requires **exactly 8 devices** on the axis and 8 ND-sharded L1 inputs (`device_operation.cpp:30-141`). | — | **8 (wrapped) on the axis; cannot shrink.** | 1D_RING or torus |
| `ttnn.all_reduce` | Calls the `experimental.all_reduce_async` composite (`ccl/all_reduce/all_reduce.cpp:20-57`). With axis None on 2D it loops per axis. Paths: **AG + local sum** when AG/RS would be composite or no dim divides n (`all_reduce_async.cpp:30-62,386-432`); otherwise **`ttnn.reduce_scatter` + `ttnn.all_gather`**. Sharded input is first converted with s2i (`:372`). | The key nests the RS and AG sub-keys. | Same as its sub-ops. | 1D |
| `ttnn.experimental.all_reduce_async` | Overloads without `buffer_tensor`: the composite above, but using `reduce_scatter_minimal_async` / `all_gather_async` when rs/ag/barrier semaphores are passed (`all_reduce_async.cpp:433-505`). With `buffer_tensor`: **AllReduceAsyncMeshWorkloadFactory**, where `one_shot` selects `create_one_shot_descriptor` (`program_factory.cpp:635`). | residual add, fp32_dest_acc, noc1_only, llama cores; needs an **even ring** and WIDTH_SHARDED input/buffer/output (`device_operation.cpp:21-175`). | Device op: 1x2 (line2) or 1x4 (line_even). | 1D (one_shot needs 1D) |
| `ttnn.experimental.llama_reduce_scatter` / `llama_rs_create_heads` (Python name; the C++ dir is `llama_reduce_scatter_create_heads`) / `llama_rs_matmul` | One factory each. Validate requires `cluster_axis==1` and **ring_devices ∈ {2,4}** (`llama_reduce_scatter_device_operation.cpp:22-83`). `llama_rs_matmul`: `second_weight_tensor` → fused mode vs `rs_tensor` (`rs_matmul_program_factory.cpp:42-49`). | `DEVICE_ORDER` (Linear/Ring), `SKIP_MCAST`, `SKIP_WRITE_BACK`; ring flag. | 1x2 or 1x4 (the ring count is kept exactly). | 1D |
| `ttnn.experimental.llama_all_gather_matmul_async` | One factory. Intermediate cores must be divisible by ring_size (`program_factory.cpp:334`), so n is kept exactly. | Ring: forward only. | Rx`n` with the other axis → 1. | 1D |
| `ttnn.experimental.all_gather_minimal_matmul_async` | One factory (`device_operation.cpp:168`), with `get_usable_topology` at `:815`. | `FABRIC_2D`, `IS_LINEAR`, `FUSE_BIAS`, `FUSE_SWIGLU`, `TRANSPOSE_B` (gather_in1), `FUSE_TERNARY`, `FSDP_FUSED`, `USE_MUX`, mcast, `GROUPED_N`/`K_FORWARD_ONLY` (`program_factory.cpp:476-1358`). 2D fabric forbids FSDP and the transposed grid, and `force_transpose` defaults to True. | Linear 1x2; Ring 1x4 (wired); FSDP n×n (2x2). | 1D or 2D |
| `ttnn.experimental.strided_all_gather_minimal_matmul_async` | One factory. **No topology downgrade**, unlike plain `strided_all_gather_async`, which forces Linear when n==2 (`strided_all_gather_async_op.cpp:83-91`). | bias, activation, ternary, swiglu, read_local_slice, signal aggregator mode. | 1x2 / 1x4 ring. | 1D |
| `ttnn.experimental.matmul_reduce_scatter_async` | One factory. It **always** uses the ring RS builder (`program_factory.cpp:71`), and ring_size is the whole mesh (`device_operation.cpp:216`), which must be even. | bias, activation, program_config kind (`MatmulMultiCoreReuseMultiCastProgramConfig`). | Whole mesh 1x2 / 1x4. | 1D |
| `ttnn.experimental.matmul_reduce_scatter_prefill` | One factory. The schedule (`matmul_reduce_scatter_prefill.cpp:170-174`) is: **Line** (Linear, or Ring with G=2); **RingBalanced** (even G≥4); **RingUnbalanced** (odd G≥3). Ring needs a wrapping fabric config. | scatter_dim −1/−2, column-major CCL. Input/weight must be **interleaved** bf16/bf8(/bf4) (`device_operation.cpp:114-190`). | Line 1x2; RingUnbal 1x3; RingBal 1x4. | 1D_RING or torus for Ring |
| `ttnn.experimental.minimal_matmul_strided_reduce_scatter_async` | One factory. Topology must be **Ring**, with no downgrade (`op.cpp:170-405`). | bias, activation, `FUSE_RS_ADDCMUL`, L1 mm window, `OUTPUT/INTERMEDIATE_IS_SHARDED`. | Ring 1x4 (or ring2 as recorded). | 1D_RING |
| `ttnn.experimental.all_to_all_async_generic` | One factory. Schedule: tilize when the input is ROW_MAJOR; bank-owned when pages > 4 and the output is DRAM interleaved; otherwise direction-owned (`program_factory.cpp:414-553`). | 2D fabric groups by first hop; **2D fabric requires cluster_axis** (`device_operation.cpp:205`). | 1x2. | 1D/2D |
| `ttnn.all_to_all_dispatch` | One factory, `AllToAllDispatchSparse`. FullPacket vs PageByPage depends on L1 fit (`all_to_all_dispatch.cpp:56-90`), **assumed FullPacket**. | `AXIS`, `DIRECTIONS`; 1D vs 2D topology branch (`writer...:279,355,417`); ring_completion (Ring + axis); `output_concat_dim`. | Axis: 1x2/1x3; Ring: 1x4; axis None: 2x2 (Mesh) / ≥3x3 torus. | 1D, 2D for axis None |
| `ttnn.all_to_all_combine` | One factory, `AllToAllCombineFromSparse`. **cluster_axis is required** (`device_operation.cpp:88`). | `REPLICATE_GROUP_AXIS`, `locally_reduced`, `output_shard_dim`; Ring double antipodal increment (`writer...:74-81`). | 1x2; Ring 1x4. | 1D |
| `ttnn.experimental.all_to_all_dispatch_metadata` | One factory. Topology is **derived**; axis is required. | `DISPATCH_ALGORITHM` (0-4), `USE_MUX` (worker_mode≠DIRECT), `SKIP_INIT_SEMAPHORE`; SPARSE_MCAST_LINEAR is rejected on Linear (`device_operation.cpp:90`). | 1x2; Ring 1x4. | 1D |
| `ttnn.experimental.selective_reduce_combine` | One factory, `UnifiedSelectReduce`. The `LOCAL_COMBINE` path is not reachable from Python. | mux v2, `REPLICATE_GROUP_AXIS`, Ring/Linear (`combine_fabric.hpp:155,163`). | 1x2; Ring 1x4. | 1D |
| `ttnn.point_to_point` | `SendReceive`: a local copy when send==recv; otherwise send + receive programs (`point_to_point_device_op.cpp:236-305`). | 1D routing needs the same row or column, else it throws; wrap route when shorter on a Ring; 2D vs 1D fabric targets (`:48-122`). | 1x2; wrap route 1x3. | 1D/2D |
| `ttnn.experimental.send_async` / `recv_async` | One factory each. | Socket DRAM vs L1; page > fabric packet → split. | 1x2 (MeshSocket). | any |
| `ttnn.experimental.neighbor_pad_async` | One factory. `is_2d` means two pad dims, not 2D fabric (`program_factory.cpp:67`). Neighbours are always Linear. | `padding_mode`, `t_front_pad`; edge devices pad themselves. First/last device are runtime args (`program_factory.cpp:486-488, 574-575`), so the class is only n1 vs line2+. | 1 dim: 1x2; 2 dims: 2x2. | 1D |
| `ttnn.mesh_partition` | **No inter-device traffic**: a per-coordinate SliceOp (`ccl/mesh_partition/device/mesh_partition_program_factory.cpp:119-142`). | axis None/0/1, layout. | 1x2 (2x2 to compare axis None vs 0 vs 1). | none |
| `ttnn.transformer.ring_joint_scaled_dot_product_attention` | One factory, `RingJointSDPAMeshWorkloadFactory`. ring_size comes from cluster_axis (`sdpa.cpp:259`), with 2D→1D topology (`:275`). | Joint mode none / replicated / sharded (`device_operation.cpp:1674`); causal; balanced zigzag; cross; sliding window (**ring 4/8 only**, `:752`); dynamic_n; split forwarding (Ring, even, >2: `factory:1828`). | Linear 1x2; Ring 1x4; sliding 1x4. | 1D (2D for ring_mla full mesh) |
| `ttnn.transformer.exp_ring_joint_scaled_dot_product_attention` | One factory with its own mux transport. Validate requires **Ring and num_links==2** (`exp_ring_joint_sdpa_device_operation.cpp:238-239`). | — | 1x4 Ring (the tests skip SP<4). | 1D_RING |
| `ttnn.transformer.sparse_ring_sdpa` | One factory (ring AG fused). | split forwarding (Ring, even, >2); remote vs local. | 1x2; 1x4 Ring. | 1D |
| `ttnn.experimental.ring_indexer_score_dsa` | `IndexerScoreDeviceOperation::select_program_factory` (`experimental/indexer_score/device/indexer_score_device_operation.cpp:422-428`): fused ring → **RingIndexerScoreDsaMeshWorkloadFactory**. | partial readiness (Ring >2, `factory:178`); full mesh (axis None) needs **2D fabric** (`:1343-1400`). | 1x2; Ring 1x4; full mesh 2x2. | 1D, 2D for axis None |

Ring-attention all-gather (shared by ring_joint, sparse_ring and the indexer): split forwarding happens on a Ring with an even ring size > 2, and only a Ring closes the loop (`experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_device_operation.cpp:782,863,1071`).

## shrink() behaviour

- **Mesh.** The smallest ring size in the same class (see the table above). `shrink` sets `mesh.shape`, `ccl.ring_size`, and `ccl.wraps` (explicit).
  - Policies: `axis` (other axis → 1); `whole` (MMRS); `exact` (llama ops and the LlamaSharded AG keep n); `fixed` (deepseek); `p2p` (coordinates rewritten to (0,0)→(0,1), or (0,2) on a 1x3 for the wrap route).
- **Per-device shapes** (gather / scatter / reduce / partition / p2p ops):
  - Each dim shrinks along a chain of halvings, down to one tile (or one aligned row). The search grows all dims together until the key matches, then shrinks each dim further while the key still holds.
  - Scatter/partition dims are re-derived as per-device output × n'.
  - Related tensors (persistent output / intermediate / outs) are recognised by shape (same, ×n, ÷n) and rewritten.
  - Sharded specs are rewritten onto ≤2 cores; ND_SHARDED is left alone.
  - Size heuristics are honoured through the key, so a shrunk input stays above the relevant gate. Gates: AG unicast 48 KB (WH ring) or 233 KB busiest-link (BH ring); RS direct ≤ 512 KB; mux > 4 KB/link.
- **Coupled ops** (fused matmul, SDPA, MoE, llama): per-device shapes are kept. Only dims that are multiples of ring_size are rescaled:
  - ring SDPA persistent K/V buffers dim −2 and `logical_n`;
  - indexer gathered K;
  - AGMM persistent output;
  - MoE: expert mapping `[..,E,D]` → `E·D'/D, D'`; combine and dispatch token dims ×n'/n.
- **Dtype (no shrunk record keeps BFLOAT8_B / BFLOAT4_B).** If neither MX nor BF16 can keep the key (shapes pinned and a size gate flips), `shrink` still replaces the dtype. It sets `shrunk["key_changed_by_dtype"] = True` and notes the new factory; the self-check exercises this with a synthetic pinned-shape RS direct→ring flip. With the real policies this does not happen, because the byte gates are monotone and the shape search compensates. Records with an unresolved (`expr`) key also get their bfp replaced, with mesh and shapes unchanged. BFLOAT8_B / BFLOAT4_B become **MXFP8_E4M3**, on TILE tensors only (MX formats are TILE-only; a tile is 1056 B: `tt_metal/api/tt-metalium/data_formats/data_format.hpp:133-135`). When MX can't be used, the note says why and the tensor falls back to BFLOAT16:
  - the op's validate lists the allowed dtypes without MX: AGMM (`all_gather_minimal_matmul_async_device_operation.cpp:243-263`), matmul_reduce_scatter_prefill (`:114-190`), all_to_all_dispatch, combine and dispatch_metadata (BF16 only);
  - MX would change the key.

  Dtype is **not** part of any key: no CCL factory or define depends on it, except through the byte-size gates, which the key already captures. No file under `ccl/`, `experimental/ccl/` or `point_to_point/` mentions MX formats, so MX support in these ops is **unverified**; the shrink notes say so.
- **Worker cores.** These are not controllable through shapes. They are fixed by num_links × directions × (workers + mux):
  - all_gather_async / reduce_scatter: ≥2 directions × (1–8 workers + 1 mux) per link;
  - ring-attention AG: `num_links*2`;
  - exp_ring_joint: a reserved column.

  So "≤2 worker cores" is not achievable for most CCLs. Every path fits inside an 8x4 grid at num_links ≤ 2.

## Quasar and tt-sim

- **Quasar CCL on this branch: not runnable.**
  - There are no `ARCH_QUASAR` / `is_quasar` references in `ccl/` or `experimental/ccl/`.
  - Quasar copies exist only for `experimental/quasar/{ring_attention_all_gather_async,high_bw_all_gather,indexer_score}`. The only test checks that they are registered with Python (`tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_quasar_op_copies.py:44-45`).
  - The fabric device API selects `tt-2xx/quasar_horizon/api_impl.h` only under `ARCH_QUASAR && IP_VARIANT_HORIZON` (`tt_metal/fabric/hw/inc/linear/api.h:1808`, `mesh/api.h:2523`). Any other Quasar variant hits `#error`, and the default variant is GRENDEL.
  - Even in that Horizon implementation, the function bodies are largely `ASSERT(false)` stubs (issue #61515).
  - There is no tt-2xx ERISC firmware (`tt_metal/hw/firmware/src/tt-2xx/` has only dm/trisc/dispatch_dm). Horizon `fabric_init` returns early ("crossbar; no ERISC", `tt_metal/fabric/fabric_init.cpp:118-121`).
  - SIMULATOR_QUASAR maps to a single-chip descriptor (`mesh_graph.cpp:139`).
- **On Quasar, `ttnn.all_gather`'s selector would always pick Multicast.** The arch switch in `all_gather_device_operation.cpp:356` falls to `default` (uncalibrated arch). Keys are computed for the SKU's arch (WH/BH).
- **tt-sim (`/localdev/bbradel/ttsim-private`): multi-chip only for WH/BH; Quasar is single-chip.**
  - WH/BH multi-chip builds exist: `wh_x2`, `wh_x8` (T3K), `wh_x32`, `bh_x2`, `bh_x4` (QB2), `bh_x8`, `bh_x32` (`src/rules.py:11-25`). They have inter-chip Ethernet peer tables (`src/topology.h:153-170`, under `TT_ARCH_VERSION <= 1`) and Ethernet firmware (`fw/eth/`).
  - The tt-sim README warns that UMD support beyond `wh_x2` is unmerged (verified tt-metal branch `micah/native-sim`).
  - `qsr` builds with `NUM_CHIPS=1` (`rules.py:22`). The only Quasar Ethernet modelled is the Keraunos HSIO MAC in self-loopback, and there is no Horizon crossbar model.
  - **So the generated multi-device tests can run today only on real WH/BH hardware, or on WH/BH tt-sim multi-chip builds. They cannot run on Quasar, in tt-metal or in tt-sim.**

## Extracted records

`python ccl.py` also runs every record in `../extract/*.json` whose op is in `OPS` through `kernel_key` and `shrink`. Last run: **898 records, 0 failures, no exceptions**. Of these, 178 have unresolved (`expr`) keys; their mesh and shapes are kept and bfp is still replaced. The rest keep their key, and no shrunk record keeps BFLOAT8_B/BFLOAT4_B.

Many records are already at minimum (1x4 ring, 1x2 line), so their mesh is unchanged.

These multi-device ops in the extracts are **not** in `OPS`: `deepseek_prefill.{combine,dispatch,dispatch_fabric2d,offset_cumsum}`, `dit_fused_distributed_{layernorm,rmsnorm}`, `halo_scatter`, `neighbor_pad_halo`, `moe_gpt`, `fused_rms_minimal`, and `transformer.ring_distributed_scaled_dot_product_attention`.

## Not modelled / assumptions

- **Wrap wiring per SKU** is guessed (see `_wires`). Set `ccl.wraps` / `ccl.fabric` in the extract when known. The default fabric is `1D`, or `1D_RING` for Ring.
- **all_gather:**
  - BH's `contribution_in_one_bank` unicast veto is not modelled;
  - walk-geometry alignment is approximated by a row-byte alignment check (16 B L1; 32/64 B DRAM);
  - the sub-core-grid core-count limit is ignored.
- **all_to_all_dispatch** FullPacket vs PageByPage (L1 fit) is assumed FullPacket. Override with `ccl.transfer_mode`.
- **send/recv** socket storage (`ccl.socket_buffer`) and the max packet size (`ccl.max_packet_bytes`, default 4352) default to L1 and 4352.
- **Unbound or sibling ops** are not covered: `strided_all_gather_async`, `strided_reduce_scatter_async`, `all_gather_matmul_async`, `all_gather_concat_heads_fused`, `rms_allgather`, `dit_fused_distributed_*`, `slice_reshard_async`, `neighbor_pad_halo`, `moe_compute`/`moe_gpt`, `reduce_to_root`, `all_broadcast`/`broadcast`. Add them if the extracts reach them.
- **Coupled ops** keep their per-device shapes, so the matmul/SDPA program configs stay valid. Shrinking those shapes needs the matmul/SDPA kernel-key modules.
- **MoE shape rescaling** keeps experts/device constant. The test generator must draw expert indices < E'.

## Coupled-shape shrink (fused CCL+matmul, ring SDPA, MoE combine)

`shrink()` ends with `_COUPLED_SHAPES`: ops whose per-device shapes the generic search keeps (policy None)
are cut to a few tiles, since their kernel keys carry no shape. Kept only if `kernel_key` is unchanged.
- all_gather_minimal_matmul_async: input [.., 64, K_l], K_l = 2 tiles (or the config's K_block), weight [n*K_l, N],
  N = 64*chunks (128 with fuse_swiglu); bias / addcmul tensors follow (device_operation.cpp:225-560).
- strided_all_gather_minimal_matmul_async: K_l = K_block tiles, N = N_block x grid-x (op.cpp:18-90).
- minimal_matmul_strided_reduce_scatter_async: explicit config -> N kept (RS needs N_block_wt <= slice_Wt,
  program.cpp:236-238), M = M_block x 2 grid rows, K = K_block; grid y capped at 2 and the RS core offset moved
  to row 2 (the recorded CoreCoord(0, 4) is off the 8x4 grid). No config -> M=K=64, N = n*256.
- ring_joint_sdpa: H=2, N_local = lcm(q_chunk, k_chunk), joint L = q_chunk, logical_n = n*N_local.
- all_to_all_combine: hidden (row-major page width) -> 256.

Left above 1M elements: `ttnn.all_reduce` [1,1,512,2880] MXFP8 (bh_quietbox_2 sku): its all-gather half picks
AllGatherUnicastFactory over Multicast by bytes (BH Linear: busiest-link bytes >= 1.05 MB,
all_gather_device_operation.cpp:253-361), so the input must stay >= ~1.32M MXFP8 elements to keep the key.
