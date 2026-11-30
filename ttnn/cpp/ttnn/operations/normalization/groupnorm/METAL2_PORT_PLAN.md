# Port Plan — normalization/groupnorm

Port plan for `ttnn/cpp/ttnn/operations/normalization/groupnorm`, ported from the `ProgramDescriptor` API to Metal 2.0.
Written during the inventory and planning steps; committed alongside the port for review.

**Scope:** two passes. Pass 1 (the sections below, up to the first *Deferred / Flagged*) ported `GroupNormShardedProgramFactory`. Pass 2 (*Pass 2 — interleaved factories*, at the end) ports `GroupNormMcastProgramFactory` and `GroupNormNoMcastProgramFactory` together, since they bind the same kernels. After pass 2 no factory of this op is on `create_descriptor`.

## Legacy Inventory

### Legacy factory shape
- Concept: `ProgramDescriptorFactoryConcept` (`create_descriptor` returning `ProgramDescriptor`), on a nested factory struct inside `program_factory_t` (`device/groupnorm_device_operation.hpp:31-53`). Not the direct-descriptor shape, so no exception 3.
- Variants (runtime kernel-source selection on `use_welford`):
  - **NW** (non-Welford): `reader_mcast_sender_unary_sharded_gn_v2.cpp`, `reader_mcast_receiver_unary_sharded_gn_v2.cpp`, `writer_unary_sharded_gn_rm_gb_v2.cpp`, `compute/groupnorm_sharded_v2.cpp`.
  - **W** (Welford): `welford_reader_mcast_sender_unary_sharded_gn_v2.cpp`, `welford_reader_mcast_receiver_unary_sharded_gn_v2.cpp`, `welford_writer_unary_sharded_gn_rm_gb_v2.cpp`, `compute/welford_groupnorm_sharded_v2.cpp`.
  - All eight sources flip together (atomic unit = this factory).
- Custom `compute_program_hash`: present at `device/groupnorm_device_operation.cpp:151` — left intact. Sharded branch hashes exactly the default (attributes + full tensor args).

### Kernels (one row per legacy `KernelDescriptor`)
| unique_id | source (NW / W) | core_ranges | CTAs (positional) | CTAs (named) | RTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|
| reader_sender | reader_mcast_sender_..._v2 / welford_reader_mcast_sender_..._v2 | sender cores (one per mcast group) | 0 recv_sem_id, 1 send_sem_id, 2 num_mcast_cores, 3 num_batch_group, 4 per_core_N(t), 5 per_core_N_bytes, 6 per_core_N_bytes_with_stride, 7 datum_size_bytes, 8 per_core_M(t), 9 tile_height; W adds 10 block_hw, 11 num_groups, 12 tile_width, 13 stats_is_fp32 | — | 0 has_first, 1 has_last, 2-5 mid rect, 6 mid count, then first rect+count (5) if has_first, last rect+count (5) if has_last, then noc x block (num_mcast_cores), noc y block (num_mcast_cores) | FUSE_GAMMA, FUSE_BETA, READER_REPACK, TILIZE_IN, UNTILIZE_OUT, WELFORD_SFPU_LOCAL_COMBINE (cond.) | O2 (unset, DM) | DM RISCV_0, `preferred_noc_for_dram_read` (WH/BH: NOC_0), dedicated |
| reader_receiver | ..._receiver_..._v2 | receiver cores (only when `use_mcast`) | 0 recv_sem_id, 1 send_sem_id, 2 num_batch_group, 3 per_core_N, 4 per_core_N_bytes, 5 ..._with_stride, 6 per_core_M, 7 tile_height; W adds 8 block_hw, 9 num_groups, 10 tile_width, 11 stats_is_fp32 | — | 0 mcast_sender_noc_x, 1 mcast_sender_noc_y | same as sender | O2 | same as sender |
| writer | writer_unary_sharded_gn_rm_gb_v2 / welford_writer_..._v2 | all cores | 0 is_mcast_sender(=1), 1 fuse_gamma, 2 fuse_beta, 3 num_cols_tile_gamma_beta, 4 per_core_N, 5 per_core_N_bytes, 6 ..._with_stride, 7 num_groups_per_core, 8 num_batches_per_core, 9 block_w, 10 gamma/beta stick size (unused), 11 reduce_factor_w, 12 reduce_factor_c, then TensorAccessorArgs gamma, beta, input_mask, negative_mask (placeholder when absent) | num_channels_per_group | 0 eps, 1 gamma `Buffer*`, 2 beta `Buffer*`, 3 input_mask `Buffer*`, 4 negative_mask `Buffer*` (0 when absent), 5-7 start ids, 8 pad scaler bits, 9 rows_valid | TILE_HW_VAL, FUSE_NEGATIVE_MASK, PAD_CORRECTION, MASK_SYNTHESIZE, NEGATIVE_MASK_SYNTHESIZE (cond.) | O2 | DM RISCV_1, `preferred_noc_for_dram_write` (WH/BH: NOC_1), dedicated |
| compute_sender | groupnorm_sharded_v2 / welford_groupnorm_sharded_v2 | sender cores | 24 positional (NW) / 25 (W) + tile_width + logical_hw + padded_hw + has_row_mask; CTA0 is_mcast_sender=1 | enable_fp32_reconfig; W adds welford_fp32_alias, cb_in0_welford, cb_in_welford, fp32_sfpu_normalizer, cb_ex_global_fp32, cb_ex2pe_fp32, sfpu_two_pass_reciprocal | none | READER_REPACK, TILIZE_IN, UNTILIZE_OUT, FUSE_NEGATIVE_MASK, FP32_DEST_ACC, WELFORD_SFPU_LOCAL_COMBINE | O3 (unset, compute) | math_fidelity, fp32_dest_acc_en, dst_full_sync_en, math_approx_mode from the resolved `compute_kernel_config`; `unpack_to_dest_mode` c_29/c_31/c_20/c_21 = UnpackToDestFp32 when `welford_fp32_alias` |
| compute_receiver | same | receiver cores (descriptor pushed even when empty) | same with CTA0 = 0 | same | none | same | O3 | same |

### CBs (sharded factory)
| index | total_size | data_format | page_size | condition | notes |
|---|---|---|---|---|---|
| c_0 (+c_16 inplace, +c_29 W-fp32) | `a.mesh_buffer().aligned_size_per_bank()` | in | tile (or buffer page under repack) | always | borrowed `a.buffer()` |
| c_16 | out tiles × tile, or output aligned size under repack | out | tile / page | !inplace | borrowed `output.buffer()` |
| c_1 (+c_31 W-fp32) | `in_CB_size` | in | tile | always | |
| c_30 | `in_CB_size` | in | tile | untilize && !neg mask | |
| c_2 | `in2_CB_size` | W: im; NW: bf16 | tile | always | NW scaler / W xmm |
| c_3 | `in3_CB_size` | bf16 | tile | always | eps |
| c_4 | `in2_CB_size` | bf16 | tile | !welford | global scaler |
| c_5 / c_6 | `in5/in6_CB_size` | gamma/beta dtype | tile | gamma / beta | |
| c_7 | `in_mask_CB_size` | mask dtype or bf16 | tile | always (caller or synthesized) | |
| c_14 | `in_negative_mask_CB_size` | neg mask dtype or bf16 | tile | neg mask or synthesized | |
| c_11 + c_12 | `repack_CB_size` | in | tile | repack | one descriptor, two indices |
| c_13 | `x_CB_size` | im | tile | always | |
| c_8 | `ex_partial_CB_size` | im | tile | always | |
| c_10 | single tile | im | tile | !welford | |
| c_15 + c_9 (+c_20 fp32 normalizer) | `ex_global_CB_size` | im | tile | always | one descriptor |
| c_17 (+c_21 fp32 normalizer) | `ex2pe_CB_size` | im | tile | always | one descriptor |
| c_26 | scalar tile | bf16 | tile | always | ones |
| c_18 / c_19 | scalar tile / block_wt × scalar tile | bf16 | tile | pad.active | rowvalid / composed mask |

No `GlobalCircularBuffer`; no `address_offset`.

### Semaphores
| id | core_type | core_ranges | initial_value |
|---|---|---|---|
| 0 reduce_sender | WORKER | all cores | 0 |
| 1 reduce_receiver | WORKER | all cores | 0 |

### Tensor accessors
| host site | originating Tensor | RTA slot |
|---|---|---|
| `groupnorm_sharded_program_factory.cpp:639,1357` | gamma | writer RTA 1 |
| `:641,1362` | beta | writer RTA 2 |
| `:643,1367` | input_mask | writer RTA 3 |
| `:648,1372` | negative_mask (NW only reads it) | writer RTA 4 |
| `:906,925` borrowed CB | input | — |
| `:946` borrowed CB | output (non-inplace) | — |

### Work split
Not `split_work_to_cores`: the shard grid is split into mcast groups (`mcast_groups`); the first core of each group is a sender, the rest are receivers. Two node sets: sender cores (`mcast_sender_cores`) and receiver cores (`mcast_receiver_cores`, empty when `use_mcast` is false).

### Shared kernels
- None of the eight sharded sources is bound by another op or by the interleaved factories (grep of each filename across `ttnn/cpp/ttnn/operations/`: only this factory). They convert in place.
- Helpers included by both sharded and interleaved kernels: `groupnorm_zero_fill.hpp` (`zero_whole_cb(uint32_t, const Noc&)`), `groupnorm_mask_synthesize.hpp`, `welford_combine.h`, `groupnorm_constants.hpp`. Left unchanged; the sharded kernels pass `dfb::` tokens, which convert to `uint32_t`.
- `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp` (shared pool, `CircularBuffer` parameter): **rung 1** — the existing fork `generate_bcast_scalar_metal2.hpp` (beside it) takes `DFB&`; the sharded writers include the fork. No new fork.

### Flags
- `compute_receiver` descriptor is pushed with an empty core range when `use_mcast` is false (`:1406`); the port simply omits that KernelSpec in that case.

## TTNN ProgramFactory
- **Concept (inherited from audit)**: `ProgramSpecFactoryConcept`
- **Custom `compute_program_hash`**: present at `device/groupnorm_device_operation.cpp:151` — leave intact.
- **Implementation notes**: `GroupNormShardedProgramFactory` swaps `create_descriptor` for `create_program_artifacts`; the mcast / no-mcast structs keep `create_descriptor`. No pybind entry point to remove.

## Planned Spec Shape

- **KernelSpecs**: `reader_sender`, `reader_receiver` (only when `use_mcast`), `writer`, `compute_sender`, `compute_receiver` (only when `use_mcast`). Same sources and source selection as legacy.
- **WorkUnitSpecs**: `senders` = {reader_sender, writer, compute_sender} on sender cores; `receivers` = {reader_receiver, writer, compute_receiver} on receiver cores (when `use_mcast`). Writer belongs to both.
- **SemaphoreSpecs**: `reduce_sender`, `reduce_receiver` on all cores (initial value 0, the default).
- **TensorParameters**: `input` (always; backs `in0`, and `out0` when inplace), `output` (non-inplace), `gamma`, `beta`, `input_mask`, `negative_mask` (each when present). All strict (relaxation `none`).
- **DataflowBufferSpecs**: one per legacy `buffer_index`, created under the same condition legacy used, with the same size, page size and format. Legacy multi-index descriptors become alias groups (`advanced_options.alias_with`): {in0, out0 (inplace), in0_welford (W-fp32)}, {in, in_welford}, {repack, repack_out}, {ex_global, ex (NW), ex_global_fp32 (fp32 normalizer)}, {ex2pe, ex2pe_fp32}. Borrowed: in0 / in0_welford / (inplace) out0 from `input`; out0 from `output`.

### DFB binding plan (P = PRODUCER, C = CONSUMER; R = {reader_sender, reader_receiver}, C* = {compute_sender, compute_receiver})

Rule used: every node where the DFB exists gets exactly one producer and one consumer. A kernel that touches the DFB keeps its FIFO role; a kernel that only references the token (constructs the object, passes the id to an init) or doesn't touch it on that node fills the open role.

| DFB | NW | W | why |
|---|---|---|---|
| in0 | P=R, C=C* | same | readers raw-peek (repack); compute reads / pops |
| in0_welford | — | self-loop C* (fp32 alias) | compute only |
| out0 | P=C*, C=R | same | compute packs; readers raw-write under repack |
| in, in_welford | self-loop C* | self-loop C* | compute only |
| out_rm (c_30) | self-loop C* | self-loop C* | compute only |
| scaler (c_2) | P=writer, C=C* | self-loop C* (accessor `xmm`) | NW writer fills scaler; W compute scratch |
| eps, input_mask, gamma, beta, scaler_global, negative_mask, ones, rowvalid | P=writer, C=C* | eps, input_mask, gamma, beta only | writer fills, compute drains |
| mask_last (c_19), x, ex2pe, ex2pe_fp32, ex_global_fp32 | self-loop C* | self-loop C* | compute only |
| repack (c_11) | P=R, C=C* | same | readers fill, compute tilizes |
| repack_out (c_12) | P=C*, C=R | same | compute untilizes, readers drain |
| ex_partial | P=C*, C=R | same | compute packs partial stats, readers read |
| ex_external | P={reader_sender, reader_receiver}, C=C* | — (not created) | sender reader fills; receiver reader holds the open role |
| ex_global | P=R, C=C* | P=R, C=C* | W: readers fill. NW: receivers' reader fills; on senders the compute kernel fills and drains it alone (see Deferred / Flagged #1) |
| ex | P=C*, C=R | — (no W kernel references it; dropped) | NW sender compute pushes, sender reader drains; receivers hold open roles |

### Preserved Multiplicity

| legacy KernelDescriptors | same-source KernelSpecs | WorkUnitSpecs | shared DFBs |
|---|---|---|---|
| compute_sender_desc + compute_receiver_desc (same source, CTA0 differs) | `compute_sender`, `compute_receiver` | `senders`, `receivers` (disjoint) | every compute-bound DFB, same role on both (disjoint node sets, legal) |

## Dropped Plumbing

| legacy location | legacy form | Metal 2.0 replacement |
|---|---|---|
| writer RTA 1-4 (`:1357-1373`) | `Buffer*` gamma / beta / input_mask / negative_mask | `TensorBinding`s `gamma`, `beta`, `input_mask`, `negative_mask` (conditional) |
| writer CTAs 13+ (`:639-651`) + kernel `TensorAccessorArgs<13>()` chain | `TensorAccessorArgs(...).append_to` | removed; `TensorAccessor(tensor::...)` |
| reader CTAs 0-1, writer — , compute — | semaphore ids | `SemaphoreBinding`s `reduce_sender`, `reduce_receiver` on both readers |
| every `tt::CBIndex::c_N` constant in the eight kernels | magic CB index | `dfb::<name>` token |
| W compute named CTAs `cb_in0_welford`, `cb_in_welford`, `cb_ex_global_fp32`, `cb_ex2pe_fp32` | CB index in a named CTA | `dfb::` tokens, selected by a new `WELFORD_FP32_ALIAS` define |
| all positional CTAs | positional | named CTAs (names = the kernel's local variable names) |
| reader_sender RTA noc x / y blocks | positional block read through `get_arg_addr` | runtime array args `noc_coord_x`, `noc_coord_y` (size = `num_mcast_cores` CTA) |
| reader_sender RTA first/last rectangle blocks | positional, present only when flagged | named RTAs, always supplied (0 when absent — the kernel already defaults them to 0) |
| writer `TensorAccessorArgs()` placeholder for absent negative mask | placeholder CTA block | removed |

## Applied Patterns
- Self-loop DFB binding / sync-free → self-loop (compute-only DFBs).
- Two-toucher → 1P+1C (writer → compute DFBs; compute ↔ reader DFBs).
- Conditional / optional resource bindings: gamma, beta, input_mask (absent under `MASK_SYNTHESIZE`), negative_mask, repack, out_rm, rowvalid / mask_last, the W fp32 aliases. CTA gates promoted to defines: `do_gamma`/`fuse_gamma` → `FUSE_GAMMA`, `do_beta`/`fuse_beta` → `FUSE_BETA` (now sent to writer and compute too), `has_row_mask` → `PAD_CORRECTION` (now sent to compute), `welford_fp32_alias` → `WELFORD_FP32_ALIAS` (new, compute).
- Aliased DFBs (legacy multi-index CBs).
- Same-FIFO aliasing (the W alias-off path, where `cb_in0_welford` etc. named the base CB; NW `dfb_rowvalid`/`dfb_mask_last` fallbacks to `ones`/`input_mask`).
- Pass DFB handles directly to LLKs / kernel-lib helpers.
- Named fields stay named; indexed collections become array arguments (noc coord blocks).
- Porting a shared kernel, rung 1 (`generate_bcast_scalar_metal2.hpp`).

## Deferred / Flagged
1. **`ex_global` (c_15) on NW sender cores**: the compute kernel both reserves/pushes and waits/pops it (locked to both roles), while on receiver cores the reader pushes and compute pops. A per-node self-loop on senders is not expressible together with 1P+1C on receivers (the validator requires a self-looped DFB's producer set to equal its consumer set). Port binds the sender reader as a cosmetic PRODUCER and the sender compute as CONSUMER; on Gen1 roles have no runtime effect (`ex_global` is not borrowed, so the borrowed-DFB R/W inference does not see it). Recorded for review.
2. **Audit "conditional DFB" items kept allocated**: the audit marked some CBs dead in some configs (e.g. c_1 for TILE input without gamma/beta, c_15 for NW without mcast, c_9 / c_10 on receivers). The kernels reference those tokens in every config, so the port keeps each DFB exactly where legacy allocated it, with role-holding bindings, rather than adding new host conditions. L1 footprint is unchanged. Only DFBs no kernel references in a config are left out there (W: c_9, c_26). Recorded for review.
3. Interleaved factories (mcast, no-mcast): ported in pass 2, below.

---

# Pass 2 — interleaved factories

## Legacy Inventory

### Legacy factory shape
- Concept: `ProgramDescriptorFactoryConcept` for `GroupNormMcastProgramFactory` and `GroupNormNoMcastProgramFactory` (nested structs in `program_factory_t`, `device/groupnorm_device_operation.hpp`). Not the direct-descriptor shape.
- Selection: `select_program_factory` (`groupnorm_device_operation.cpp:46`) picks no-mcast when `batch >= num_virtual_rows`, i.e. every core holds at least one whole batch, so every no-mcast "mcast group" is one core.
- Runtime source selection on `use_welford`; both factories bind the same sources:
  - **NW**: `dataflow/reader_mcast_sender_unary_gn.cpp`, `dataflow/reader_mcast_receiver_unary_gn.cpp` (mcast only), `dataflow/writer_unary_gn_rm_gb.cpp`, `compute/groupnorm.cpp`.
  - **W**: `dataflow/welford_reader_mcast_sender_unary_gn.cpp`, `dataflow/welford_reader_mcast_receiver_unary_gn.cpp` (mcast only), `dataflow/welford_writer_unary_gn_rm_gb.cpp`, `compute/welford_groupnorm.cpp`.
- Welford interleaved requires TILE input and output (`groupnorm_device_operation.cpp:206-213`), so the W kernels' `TILIZE_IN` / `UNTILIZE_OUT` paths are unreachable from these factories.
- Custom `compute_program_hash`: `device/groupnorm_device_operation.cpp:151` — left intact (adds the two L1-dependent replay flags from `select_interleaved_plan`).

### Kernels — mcast (one row per legacy `KernelDescriptor`)
| unique_id | source (NW / W) | core_ranges | CTAs | RTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|
| reader_sender | reader_mcast_sender_unary_gn / welford_… | mcast senders | named: reduce_{receiver,sender}_semaphore_id, num_cores_per_mcast_group, num_batch_group, num_batches, per_core_N, per_core_N_bytes, per_core_N_bytes_with_stride, datum_size_bytes, per_core_M, TILE_HEIGHT, TILE_WIDTH, block_h/w/hw, num_cols_per_group, num_tiles_per_batch, block_w_last, GROUP_SIZE_IS_POWER_OF_2, GROUP_SIZE_SMALLER_THAN_TILE_W, group_row_offset, num_out_blocks, num_channels_per_group, num_rows_per_group, welford_fp32_alias, cb_in0_welford, stats_is_fp32, sfpu_two_pass_l1_replay; positional: TensorAccessorArgs(input), TensorAccessorArgs(output) | 0 input `Buffer*`, 1 output `Buffer*`, 2 start_id, 3 out_start_id, 4 Wt, 5-6 has_first/has_last, 7-10 mid rect, 11 mid count, first block (5) if has_first, last block (5) if has_last, noc x block, noc y block | WELFORD_SFPU_LOCAL_COMBINE, FUSE_GAMMA, FUSE_BETA, READER_REPACK, TILIZE_IN, UNTILIZE_OUT (cond.) | O2 (unset, DM) | DM RISCV_0, preferred DRAM-read NOC |
| reader_receiver | …receiver… | mcast receivers | as sender minus num_cores_per_mcast_group | 0-4 as sender, 5-6 sender noc x/y | same | O2 | same |
| writer | writer_unary_gn_rm_gb / welford_… | all cores | named: is_mcast_sender (=1 everywhere), fuse_gamma, fuse_beta, num_cols_tile_gamma_beta, per_core_M, per_core_N, per_core_N_bytes, …_with_stride, num_groups_per_core, num_batches_per_core, num_cols_per_group, num_channels_per_group, num_tiles_per_batch, block_w_last, GROUP_SIZE_*, group_row_offset, num_out_blocks, block_h/w/hw, groupnorm_mode, TILE_WIDTH, TILE_HW, reduce_factor_w/c, logical_hw, padded_hw, pad_scaler_bits, has_row_mask, page_size (unread); positional: TensorAccessorArgs output, gamma, beta, input_mask (placeholders when absent) | 0 eps, 1 output, 2 gamma, 3 beta, 4 input_mask (`Buffer*` or 0), 5 out_start_id, 6-8 gamma/beta/mask start ids, 9 Wt, 10 mask_rows_valid (synth) or row-masked set start (NW reads it; W does not) | UNTILIZE_OUT, MASK_SYNTHESIZE | O2 | DM RISCV_1, preferred DRAM-write NOC |
| compute_sender | groupnorm / welford_groupnorm | mcast senders | all named, incl. do_gamma, do_beta, fp32_sfpu_normalizer, cb_normalize_in_fp32, cb_ex_global_fp32, cb_ex2pe_fp32, welford_fp32_alias, welford_unpack_fp32_active, cb_in0_welford, enable_fp32_reconfig | none | WELFORD_SFPU_LOCAL_COMBINE, READER_REPACK, TILIZE_IN, UNTILIZE_OUT, FP32_DEST_ACC | O3 (unset, compute) | math_fidelity, fp32_dest_acc_en, dst_full_sync_en, math_approx_mode from the resolved config (packer_l1_acc resolved, no counterpart); `unpack_to_dest_mode` UnpackToDestFp32 on c_29 when welford_unpack_fp32_active, c_19 when welford_fp32_alias, c_7/c_11 when fp32_sfpu_normalizer |
| compute_receiver | same | mcast receivers | same, is_mcast_sender = 0 | none | same | O3 | same |

### Kernels — no-mcast
Same sources, no receiver kernels. Per core group g ∈ {1, 2}: reader (`mcast_sender_cores_group_g`), writer (`all_cores_group_g`), compute (`mcast_sender_cores_group_g`). Group-dependent CTAs: num_batch_group, num_batches, per_core_M, block_h, block_hw, num_tiles_per_batch, num_rows_per_group, sfpu_two_pass_l1_replay, reduce_factor_w/c, pad_scaler_bits, sfpu_two_pass_reciprocal. Group-2 reader/compute descriptors are pushed with empty core ranges when batches split evenly. The reader's `reduce_receiver_semaphore_id` is 0, the same as the one sender semaphore.

### CBs (index → kernel-side name; † = per core group in no-mcast)
| index | name | size | format | condition |
|---|---|---|---|---|
| c_0 (+c_19 W-fp32 alias) | in0 / in0_welford | in0_CB_size † (replay size under L1 replay) | in | always |
| c_16 | out0 | out_CB_size † | out | always |
| c_29 | in | in_CB_size † | in | always |
| c_17 | in_resident | in_tilized_CB_size † | in | NW && tilize_in |
| c_30 | out_rm | in_CB_size † | in | untilize_out |
| c_20 | reread_rm | in_CB_size † | in | untilize_out && NW |
| c_2 | scaler | 1 tile | im | NW |
| c_3 | eps | 1 bf16 tile | bf16 | always |
| c_4 | scaler_global | 1 tile | im | NW |
| c_5 / c_6 | gamma / beta | per_core_Nt tiles | gamma/beta | present |
| c_28 | input_mask | in_mask_CB_size | mask or bf16 | always (caller or synthesized) |
| c_26 + c_31 | repack / repack_out | repack_CB_size | in | repack (unreachable) |
| c_24 | x | x_CB_size † | im | always |
| c_25 | xmm | xmm_CB_size † | im | always |
| c_23 | reread_out | xmm2_CB_size † | im | NW |
| c_22 | reread_write_out | xmm3_CB_size † | im | always |
| c_8 | ex_partial | ex_partial_CB_size | im | always |
| c_21 | ex2_partial | ex_partial_CB_size | im | NW |
| c_10 | ex_external | ceil(padded blocks × mcast cores × slot pitch / tile) tiles | im | NW |
| c_15 + c_9 (+c_7) | ex_global / ex / ex_global_fp32 | ex_global_CB_size | im | always (one descriptor) |
| c_14 + c_13 | ex2_global / ex2 | 1 tile | im | NW (one descriptor) |
| c_27 (+c_11) | ex2pe / ex2pe_fp32 | ex2pe_CB_size | im | always |

No `GlobalCircularBuffer`, no `address_offset`.

### Semaphores
- mcast: id 0 reduce_sender, id 1 reduce_receiver; all cores; initial 0.
- no-mcast: id 0 reduce_sender only; all cores; initial 0.

### Tensor accessors
| site | tensor | RTA |
|---|---|---|
| readers (NW and W) | input | 0 |
| readers (only NW reads it) | output | 1 |
| writer | output, gamma, beta, input_mask | 1-4 |

### Work split
`derive_groupnorm_interleaved_geometry` + `grid_to_cores`; mcast groups formed per column of virtual rows. no-mcast: two core groups by batches per core (`equal_batches_per_core` / `last_row_with_extra_batch`).

### Shared kernels
- The four W kernels are **lent** to `experimental/ccl/dit_fused_distributed_groupnorm` (`dit_fused_distributed_groupnorm_program_factory.cpp:526, 537, 579, 682`). No `_metal2` sibling existed → **rung 2**: `<stem>_metal2.cpp` created beside each, pointer comment added to each original. Fork binding vocabulary: `dfb::` in0, in0_welford (`WELFORD_FP32_ALIAS`), in, out0, out_rm, reread_write_out, eps, gamma / beta (`FUSE_GAMMA` / `FUSE_BETA`), input_mask, x, xmm, ex_partial, ex_global, ex_global_fp32 / ex2pe_fp32 (`FP32_SFPU_NORMALIZER`), ex2pe, repack / repack_out (`READER_REPACK`); `tensor::` src, out, gamma, beta, input_mask; `sem::` reduce_sender, reduce_receiver.
- The four NW kernels are bound only by these two factories (the dit hits are substring matches of the W names; `tests/.../test_normalization.cpp` hits are comments) → converted in place.
- `groupnorm_zero_fill.hpp` (`zero_whole_cb`): after this pass called only by Metal 2.0 kernels (this pass's NW sender reader, the sharded sender reader) → body moved to the DFB size getter, renamed `zero_whole_dfb`.
- `generate_bcast_scalar.hpp`: rung 1, existing fork `generate_bcast_scalar_metal2.hpp`.

### Flags
- `READER_REPACK` is unreachable in both factories (geometry forces tile-aligned widths). Ported as-is; its bindings are derived but never exercised.

## TTNN ProgramFactory
- **Concept (inherited from audit)**: `ProgramSpecFactoryConcept` for both.
- **Custom `compute_program_hash`**: `device/groupnorm_device_operation.cpp:151` — leave intact.
- **Implementation notes**: both structs swap `create_descriptor` for `create_program_artifacts`; the now-unused legacy descriptor include leaves the device-op header. No pybind entry point.

## Planned Spec Shape
- **KernelSpecs**: mcast — reader_sender, reader_receiver, writer, compute_sender, compute_receiver (receiver specs only when receivers exist). no-mcast — reader / writer / compute per core group (`*_group_1`, `*_group_2`; group 2 only when it has cores).
- **WorkUnitSpecs**: mcast — senders {reader_sender, writer, compute_sender}, receivers {reader_receiver, writer, compute_receiver}. no-mcast — group_1, group_2, each {reader, writer, compute} on `all_cores_group_g` (equal to the sender set; asserted).
- **SemaphoreSpecs**: as legacy (2 for mcast, 1 for no-mcast). no-mcast binds its one semaphore under both reader accessor names.
- **TensorParameters**: input, output, gamma / beta / input_mask when present. All strict.
- **DataflowBufferSpecs**: one per legacy `buffer_index`, under the legacy condition, size, page size and format; multi-index descriptors become alias groups. no-mcast: † buffers get one spec per core group (`<name>`, `<name>_group_2`) bound under the same kernel-side name, since a spec has one size.

### DFB binding plan (R = readers, W = writer(s), C* = computes; self = compute self-loop)
| DFB | binding | why |
|---|---|---|
| in0, in0_welford | P=R, C=C* | readers stream it, compute drains |
| out0 | TILE out with gamma/beta: P=C*, C=W; repack + ROW_MAJOR: P=C*, C=R; otherwise self | the writer drains the affine result only in the first case |
| in | self | compute-only (gamma→beta hop; W tilize target) |
| in_resident | self | compute tilizes and re-reads |
| out_rm | P=C*, C=W | compute untilizes, writer drains |
| reread_rm | P=R, C=C* | reader gathers rows, compute tilizes |
| scaler, eps, scaler_global, gamma, beta, input_mask | P=W, C=C* | writer fills; receiver compute holds the consumer role on scaler_global (the writer pushes it on every core) |
| repack / repack_out | P=R, C=C* / P=C*, C=R | as pass 1 |
| x, xmm, ex2pe, ex2pe_fp32, ex_global_fp32 | self | compute-only |
| reread_out | TILE out: P=R, C=C*; ROW_MAJOR out: self | compute tilizes reread_rm into it for ROW_MAJOR |
| reread_write_out | TILE out without gamma/beta: P=C*, C=W; otherwise self | |
| ex_partial, ex2_partial | P=C*, C=R | |
| ex_external | P=R, C=C* | sender reader gathers; receiver reader holds the open role |
| ex_global, ex2_global | mcast: P=R, C=C*; no-mcast NW: self; W: P=R, C=C* | no-mcast NW has no reader toucher |
| ex, ex2 | P=C*, C=R | aliases of ex_global / ex2_global; W: ex not created (no W kernel names it) |

## Preserved Multiplicity
| legacy KernelDescriptors | KernelSpecs | WorkUnitSpecs | shared DFBs |
|---|---|---|---|
| mcast compute_sender + compute_receiver | compute_sender, compute_receiver | senders, receivers (disjoint) | same role on both |
| no-mcast reader / writer / compute × 2 groups | `*_group_1`, `*_group_2` | group_1, group_2 (disjoint) | shared DFBs bound by both groups in the same role; † DFBs per group |

## Dropped Plumbing
| legacy | form | replacement |
|---|---|---|
| reader RTA 0/1, writer RTA 1-4 | `Buffer*` | `TensorBinding`s src / out (readers), out / gamma / beta / input_mask (writer) |
| reader / writer positional CTAs | `TensorAccessorArgs(...).append_to` + kernel `TensorAccessorArgs<0>()` chains | removed; `TensorAccessor(tensor::...)` |
| reader named CTAs reduce_*_semaphore_id | semaphore ids | `SemaphoreBinding`s reduce_sender / reduce_receiver |
| every `tt::CBIndex::c_N` in the eight kernels | magic index | `dfb::` tokens |
| named CTAs cb_in0_welford, cb_normalize_in_fp32, cb_ex_global_fp32, cb_ex2pe_fp32, welford_fp32_alias, fp32_sfpu_normalizer | CB index / gate | `dfb::` tokens selected by new defines `WELFORD_FP32_ALIAS` (readers, compute) and `FP32_SFPU_NORMALIZER` (compute) |
| named CTAs do_gamma / do_beta (compute), fuse_gamma / fuse_beta (writer) | gate | `FUSE_GAMMA` / `FUSE_BETA` defines (already sent to the readers) |
| named CTAs TILE_HEIGHT, TILE_WIDTH, TILE_HW; reader num_cores_per_mcast_group | name | renamed to the kernel locals tile_height, tile_width, tile_hw, num_mcast_cores |
| all positional RTAs | positional | named RTAs; noc x / y blocks → runtime arrays noc_coord_x / noc_coord_y; first / last rectangles always supplied (0 when absent) |
| unused CB-index locals (readers `dfb_x_id` = c_24; writers `dfb_in_id` = c_29) | dead constants | removed |

## Applied Patterns
- Self-loop and two-toucher 1P+1C; conditional bindings through defines (`FUSE_GAMMA`, `FUSE_BETA`, `WELFORD_FP32_ALIAS`, `FP32_SFPU_NORMALIZER`, plus existing `UNTILIZE_OUT`, `READER_REPACK`, `TILIZE_IN`, `MASK_SYNTHESIZE`); aliased DFBs; same-FIFO aliasing (W `in0_welford` falls back to `in0` when the alias is off, as legacy); multi-variant factory; named fields / arrays; porting a shared kernel (rung 2 ×4, rung 1 ×1).

## Deferred / Flagged
1. **Mixed census on ex_global / ex2_global (mcast NW)** — same gap as pass 1 #1: the sender compute fills and drains it, the receiver reader fills it. The sender reader is bound as a cosmetic PRODUCER.
2. **Dead-in-some-config DFBs kept allocated** (as pass 1 #2): out0 without gamma/beta, `in` outside NW gamma+beta, reread_write_out under W with gamma or beta, no-mcast ex / ex2 (group size 1). Each keeps its legacy allocation with a role-holding binding, because the kernels name the token in every config. Only W `ex` (named by no W kernel) is dropped; it shares ex_global's allocation, so L1 is unchanged.
3. **W `TILIZE_IN` / `UNTILIZE_OUT` bindings** are not planned: unreachable for groupnorm. The forks convert those paths mechanically for their future consumer.
