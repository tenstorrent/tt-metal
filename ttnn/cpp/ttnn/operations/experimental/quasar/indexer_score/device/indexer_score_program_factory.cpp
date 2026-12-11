// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "indexer_score_program_factory.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"    // get_linearized_index_from_physical_coord
#include "indexer_score_host_common.hpp"         // shared causal geometry / device index / persistent-cache args
#include "kernels/indexer_score_work_split.hpp"  // shared host/device causal work-split formula

namespace ttnn::operations::experimental::quasar::indexer_score::program {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace tt::tt_metal;

constexpr const char* kReaderSource =
    "ttnn/cpp/ttnn/operations/experimental/quasar/indexer_score/device/kernels/reader_indexer_score_metal2.cpp";
constexpr const char* kWriterSource =
    "ttnn/cpp/ttnn/operations/experimental/quasar/indexer_score/device/kernels/writer_indexer_score_metal2.cpp";
constexpr const char* kComputeSource =
    "ttnn/cpp/ttnn/operations/experimental/quasar/indexer_score/device/kernels/compute_indexer_score_metal2.cpp";

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const TensorParamName Q{"q"};
const TensorParamName K{"k"};
const TensorParamName W{"w"};  // q placeholder when synthesize_gate
const TensorParamName OUT{"out"};

// This device's SP-ring index and TP-rank (along seq_shard_axes[1], the 2D SP×TP query sub-shard; 0 when not
// sub-sharded or single-device), from its mesh coordinate. Single-sourced so the cache miss and the cache-hit
// override derive the same causal geometry.
struct CoordRanks {
    uint32_t device_index;
    uint32_t tp_index;
};
CoordRanks coord_ranks(const operation_attributes_t& args, const ttnn::MeshCoordinate& coord, const Tensor& q) {
    const uint32_t device_index = device_index_for(args, coord, q);
    const uint32_t tp_index = (args.tp_axis().has_value() && q.device_storage().get_coords().size() > 1)
                                  ? ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, args.tp_axis())
                                  : 0u;
    return {device_index, tp_index};
}

// The run args a dispatch re-derives: every tensor binding, and the hash-excluded cache_batch_idx / kv_len /
// chunk_start (per coordinate). Everything else (multicast axes, per-core identities) derives from hashed
// inputs and is set once at the cache miss.
ProgramRunArgs dispatch_run_args(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    const tensor_return_value_t& out,
    const ttnn::MeshCoordinate& coord) {
    const uint32_t Sq = tensors.q.logical_shape()[2];
    const auto [k_batch_page_offset, kv_len_tiles] = persistent_cache_args(args, tensors.k);
    const auto [device_index, tp_index] = coord_ranks(args, coord, tensors.q);
    const auto geom = device_causal_geometry(args, device_index, tp_index, Sq);
    const KernelRunArgs::CommonRuntimeArgValues causal_args{
        {"kv_len", kv_len_tiles},
        {"chunk_start", geom.chunk_start_tiles},
        {"straddle_q", geom.straddle_q_tile},
        {"straddle_jump", geom.straddle_jump_tiles}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        KernelRunArgs{
            .kernel = READER,
            .common_runtime_arg_values = {{"batch_offset", k_batch_page_offset}, {"kv_len", kv_len_tiles}}},
        KernelRunArgs{.kernel = COMPUTE, .common_runtime_arg_values = causal_args},
        KernelRunArgs{.kernel = WRITER, .common_runtime_arg_values = causal_args}};
    run_args.tensor_args = {
        {Q, tensors.q.mesh_tensor()},
        {K, tensors.k.mesh_tensor()},
        {W, tensors.weights.mesh_tensor()},
        {OUT, out.mesh_tensor()}};
    return run_args;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

// Banded-product schedule: the work space (group_count q-row-groups x band_count k-bands) tiles onto a
// rows_used x cols_used core rectangle -- groups -> rows (q/w mcast along a row), bands -> columns (k
// mcast down a column). One cell = one QC x up-to-KC work unit. See indexer_score_work_split.hpp.
ttnn::device_operation::MeshWorkloadArtifacts IndexerScoreProgramFactory::create_mesh_workload_artifacts(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    using namespace CMAKE_UNIQUE_NAMESPACE;

    const auto& q = tensors.q;
    const auto& k = tensors.k;
    const auto& w = tensors.weights;

    // Inputs and knobs are validated in IndexerScoreDeviceOperation::validate_on_program_cache_miss;
    // here we only derive tile dims and the one build-specific (subblock) constraint.
    const uint32_t Hi = q.logical_shape()[1];
    const uint32_t Sq = q.logical_shape()[2];
    const uint32_t D = q.logical_shape()[3];
    const uint32_t T = k.logical_shape()[2];

    const uint32_t Sqt = Sq / tt::constants::TILE_HEIGHT;
    const uint32_t Tt = T / tt::constants::TILE_WIDTH;
    const uint32_t Dt = D / tt::constants::TILE_WIDTH;

    // Work-unit knobs, converted from elements to tiles / heads.
    const auto& cfg = args.program_config;
    const uint32_t QC = cfg.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t KC = cfg.k_chunk_size / tt::constants::TILE_WIDTH;
    const uint32_t HB = resolve_head_group(cfg, Hi);

    // num_groups: G==1 sums all heads (DSA/GLM); G>1 sums Hi/G heads per group into G planes (M3). The
    // subblock height and cb_qk batch key off the per-plane width: HB when G==1, plane_heads when G>1.
    const uint32_t G = args.num_groups;
    const uint32_t plane_heads = Hi / G;
    const uint32_t subblock_basis = (G > 1) ? plane_heads : HB;

    // block-max-pool: 0 = off; >0 = max over each block_size-key block -> [.,.,Sq,T/block_size] (M3).
    // block_tiles k-tiles per block; a unit's KC tiles pool to blocks_per_unit block scores.
    const uint32_t block_tiles = args.block_size ? args.block_size / tt::constants::TILE_WIDTH : 0;
    const bool block_pool = block_tiles != 0;
    const uint32_t blocks_per_unit = block_pool ? (KC / block_tiles) : KC;

    // Compute knobs from the resolved config (validate guarantees fp32_dest_acc_en / dst_full_sync_en false).
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(q.device()->arch(), args.compute_kernel_config);

    // qk matmul subblock: heads are output rows, k column is 1 tile wide, so only the subblock height matters.
    const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;  // half-sync, as in sdpa_program_factory
    const uint32_t qk_subblock_h =
        ttnn::prim::detail::determine_largest_subblock_size(subblock_basis, 1, dst_size).first;
    TT_FATAL(
        subblock_basis % qk_subblock_h == 0,
        "per-plane head count {} must be divisible by qk_subblock_h={}",
        subblock_basis,
        qk_subblock_h);

    // QC/KC/HB are verbatim from the config (no auto-tune; caller owns the trade-off, oversized fails at
    // CB allocation).

    // ---- banded-product schedule -------------------------------------------------------------
    // groups -> rows (phase-stack when group_count > grid_y), bands -> columns (each owns a contiguous chunk).
    // When the group dimension leaves grid rows idle (short sequences: group_count < grid_y), replicate each
    // group across num_blocks row-blocks and split its band range across them (a band-chunk per block). Cells
    // in different blocks write disjoint output columns -- no cross-core reduce -- and each block's k-mcast
    // stays a contiguous per-column rectangle (a block's group_rows rows share that block's band-chunk).
    const uint32_t group_count = Sqt / QC;
    const uint32_t band_count = units_in_group(KC, Tt);  // ceil(Tt/KC)
    const auto grid = q.device()->compute_with_storage_grid_size();
    const uint32_t grid_x = grid.x, grid_y = grid.y;

    const uint32_t group_rows = rows_for_groups(group_count, grid_y);
    const uint32_t cols_used = cols_for_bands(band_count, grid_x);
    // Row-block replication factor (shared with the perf model so their core counts can't drift): fill the
    // idle rows (grid_y / group_rows), but never finer than one band per (block, column) cell. num_blocks==1
    // is the original single-band-row schedule -- the deployed long-sequence cases, where group_rows fills
    // grid_y.
    const uint32_t num_blocks = band_row_blocks(group_count, band_count, grid_x, grid_y);
    const uint32_t rows_used = group_rows * num_blocks;
    // Phase-stack count: groups dealt round-robin onto the group_rows rows (1 when group_rows == group_count).
    const uint32_t num_groups = group_count / group_rows;

    // Widest cell's band count: the streaming q-mcast pad target (the kernels pad each row to max_bands with
    // q-only phantom bands so the rendezvous stays uniform). Widest block has ceil(band_count/num_blocks)
    // bands; its widest column ceil(that/cols_used).
    const uint32_t bands_in_widest_block = (band_count + num_blocks - 1) / num_blocks;
    const uint32_t max_bands = (bands_in_widest_block + cols_used - 1) / cols_used;

    const CoreRange core_rect(CoreCoord{0, 0}, CoreCoord{cols_used - 1, rows_used - 1});
    const CoreRangeSet core_ranges(core_rect);

    // Physical coords of the used rectangle, indexed [row][col], for the mcast bounding boxes below.
    std::vector<std::vector<CoreCoord>> phys(rows_used, std::vector<CoreCoord>(cols_used));
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            phys[row][col] = q.device()->worker_core_from_logical_core(CoreCoord{col, row});
        }
    }

    // k-mcast shares a block's band-chunk down its group_rows rows; q/w-mcast needs >1 column along a row
    // (both HB-independent).
    const uint32_t k_mcast_on = (group_rows > 1) ? 1u : 0u;
    const uint32_t q_mcast_on = (cols_used > 1) ? 1u : 0u;

    // 3 semaphores per multicast direction: send (receivers ready), recv (sender relays valid in), valid (the
    // reader sets it to 1). Mirrors SDPA chain_link's handshake. Declared whether or not the direction is on, so
    // the reader names them unconditionally.
    Group<SemaphoreSpec> semaphores;
    Group<SemaphoreBinding> semaphore_bindings;
    for (const char* name : {"k_send", "k_recv", "k_valid", "q_send", "q_recv", "q_valid"}) {
        semaphores.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{name}, .target_nodes = core_ranges});
        semaphore_bindings.push_back(
            SemaphoreBinding{.semaphore_spec_name = SemaphoreSpecName{name}, .accessor_name = name});
    }

    const uint32_t bf16_tile = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t fp32_tile = tt::tile_size(tt::DataFormat::Float32);

    // q (srcB) and k (srcA) are matmul inputs; either may be bfp8_b to halve its footprint (w stays bf16).
    const bool q_is_bfp8 = q.dtype() == tt::tt_metal::DataType::BFLOAT8_B;
    const bool k_is_bfp8 = k.dtype() == tt::tt_metal::DataType::BFLOAT8_B;
    // Fused single-head fast path: one head/plane, no ReLU, bf16 q -> the matmul writes the gated score
    // straight to the accumulator (cb_qk sized to 1, cb_out_strip deepened). Composes with the multicast.
    // bfp8 q is EXCLUDED: the in-place gate-fold (scale_q_by_w_inplace) re-packs gated q to bfp8 and the
    // matmul then misreads it (PCC ~0, garbage magnitudes) -- bf16 q has no shared-exponent section so it is
    // unaffected. bfp8 q therefore stays on the non-fused path (gate applied on the fp32 matmul output).
    const bool fuse_single = (plane_heads == 1) && !args.apply_relu && !q_is_bfp8;
    // Fused + mcast: K is one block -> wait whole chunk. Fused + no mcast: stream K in column sub-chunks.
    const bool fused_stream_k = fuse_single && (k_mcast_on == 0) && (q_mcast_on == 0);
    const tt::DataFormat q_fmt = q_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const tt::DataFormat k_fmt = k_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t q_tile = tt::tile_size(q_fmt);
    const uint32_t k_tile = tt::tile_size(k_fmt);

    const bool stream_heads = HB < Hi;

    // One-line schedule/mcast summary (per cache miss) for profiling.
    log_debug(
        tt::LogOp,
        "indexer_score schedule: G={} U={} grid={}x{} group_rows={} num_blocks={} rows_used={} cols_used={} "
        "num_groups={} max_bands={} stream_heads={} k_mcast={} q_mcast={}",
        group_count,
        band_count,
        grid_x,
        grid_y,
        group_rows,
        num_blocks,
        rows_used,
        cols_used,
        num_groups,
        max_bands,
        stream_heads ? 1 : 0,
        k_mcast_on,
        q_mcast_on);

    const tt::DataFormat acc_fmt = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t acc_tile = fp32_dest_acc_en ? fp32_tile : bf16_tile;
    // cb_qk buffers a batch of relu(q.kT) tiles so compute runs the batch's matmuls then mul+accumulates,
    // hoisting the matmul<->eltwise reinit out of the per-head loop (shared with the fused factory).
    const auto [qk_batch_heads, qk_col_batch] = dsa_qk_batching(subblock_basis, QC, KC, stream_heads);
    // G>1 reuses the full-strip path (the fallback is not wired for groups); only fires if plane_heads
    // exceeds the batch cap (QC>1 with plane_heads>32).
    TT_FATAL(
        G == 1 || qk_col_batch > 1,
        "num_groups {}>1 requires the full-strip path (got qk_col_batch=1; plane_heads {} likely > batch cap)",
        G,
        plane_heads);
    // cb_out_strip holds the pooled/untilized output, normally double-buffered. The fused block-pool path
    // deepens it to the whole unit's blocks so the pool and writer decouple (no 2-row-ring mutual stall).
    const uint32_t out_strip_tiles =
        (fuse_single && block_pool) ? (QC * blocks_per_unit) : 2 * (block_pool ? blocks_per_unit : KC);

    // One tile per entry. cb_qk stages the matmul output for the gate-mul phase; the fused path writes straight
    // to the accumulator, so cb_qk is unused there (1 tile, L1 spent on a deeper cb_out_strip). cb_acc_strip
    // accumulates a whole unit's QC*KC strip, then untilizes under ONE pack_untilize bracket: max(2*KC, .) keeps
    // the QC<=2 double buffer and a whole multiple of QC*KC so a push never wraps mid-unit. Block-max-pool only:
    // cb_scaler = one 1.0 reduce-MAX tile.
    const auto dfb = [](const char* name, uint32_t entries, tt::DataFormat fmt, uint32_t tile_bytes) {
        return DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = tile_bytes,
            .num_entries = entries,
            .data_format_metadata = fmt};
    };
    Group<DataflowBufferSpec> dataflow_buffers = {
        dfb("q", (stream_heads ? 2 : 1) * HB * QC * Dt, q_fmt, q_tile),
        dfb("k", 2 * KC * Dt, k_fmt, k_tile),
        dfb("w", Hi * QC, tt::DataFormat::Float16_b, bf16_tile),
        dfb("mask", args.key_compression_ratio + 1, tt::DataFormat::Float16_b, bf16_tile),
        dfb("qk", fuse_single ? 1u : (qk_col_batch * qk_batch_heads), acc_fmt, acc_tile),
        dfb("out_strip", out_strip_tiles, tt::DataFormat::Float16_b, bf16_tile),
        dfb("acc_strip", std::max(2u * KC, QC * KC), acc_fmt, acc_tile)};
    Group<DFBBinding> reader_dfbs = {
        ProducerOf(DFBSpecName{"q"}, "q"),
        ProducerOf(DFBSpecName{"k"}, "k"),
        ProducerOf(DFBSpecName{"w"}, "w"),
        ProducerOf(DFBSpecName{"mask"}, "mask")};
    Group<DFBBinding> compute_dfbs = {
        ConsumerOf(DFBSpecName{"q"}, "q"),
        ConsumerOf(DFBSpecName{"k"}, "k"),
        ConsumerOf(DFBSpecName{"w"}, "w"),
        ConsumerOf(DFBSpecName{"mask"}, "mask"),
        ProducerOf(DFBSpecName{"qk"}, "qk"),
        ConsumerOf(DFBSpecName{"qk"}, "qk"),
        ProducerOf(DFBSpecName{"acc_strip"}, "acc_strip"),
        ConsumerOf(DFBSpecName{"acc_strip"}, "acc_strip"),
        ProducerOf(DFBSpecName{"out_strip"}, "out_strip")};
    Group<DFBBinding> writer_dfbs = {ConsumerOf(DFBSpecName{"out_strip"}, "out_strip")};
    // The writer's one-tile row-assembly buffer for the pooled output.
    Group<ScratchpadSpec> scratchpads;
    Group<ScratchpadBinding> writer_scratchpads;
    if (block_pool) {
        dataflow_buffers.push_back(dfb("scaler", 1, tt::DataFormat::Float16_b, bf16_tile));
        reader_dfbs.push_back(ProducerOf(DFBSpecName{"scaler"}, "scaler"));
        compute_dfbs.push_back(ConsumerOf(DFBSpecName{"scaler"}, "scaler"));
        scratchpads.push_back(
            ScratchpadSpec{.unique_id = ScratchpadSpecName{"pool_scratch"}, .size_per_node = bf16_tile});
        writer_scratchpads.push_back(ScratchpadBinding{
            .scratchpad_spec_name = ScratchpadSpecName{"pool_scratch"}, .accessor_name = "pool_scratch"});
    }

    // MSA synthesizes the constant gate in-kernel (no weights tensor / no fill op): the reader fills cb_w
    // with `gate_scale` instead of reading DRAM, and the weights binding is the unused q placeholder.
    // Pack the scale into a bf16 pair (two values per word) for the reader's word-wise fill.
    const uint16_t gate_scale_bf16 = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, args.gate_scale) >> 16);
    const uint32_t gate_scale_bits = (static_cast<uint32_t>(gate_scale_bf16) << 16) | gate_scale_bf16;

    // invP KEY remap: keyed on key_stripes()/key_stripe_chunk(), NOT block_cyclic->{sp, chunk_local} -- under KV
    // dedup the keys are striped finer than the queries, and the causal geometry stays on the query pair.
    uint32_t bc_chunk_local = 1;
    uint32_t bc_sp = 1;
    uint32_t bc_shard_stride_gap = 0;
    uint32_t bc_slab_stride_gap = 0;
    if (args.has_block_cyclic()) {
        bc_sp = args.key_stripes();
        bc_chunk_local = args.key_stripe_chunk() / tt::constants::TILE_WIDTH;
        bc_shard_stride_gap = (Tt / bc_sp) - bc_chunk_local;
        bc_slab_stride_gap = bc_chunk_local * (bc_sp - 1);
    }

    // Dims and schedule, the same in every kernel.
    const KernelSpec::CompileTimeArgs common_ct = {
        {"num_heads", Hi},
        {"q_len_tiles", Sqt},
        {"k_len_tiles", Tt},
        {"head_dim_tiles", Dt},
        {"q_tiles_per_unit", QC},
        {"k_tiles_per_unit", KC},
        {"heads_per_group", HB},
        {"num_out_groups", G},
        {"block_tiles", block_tiles},
        {"key_compression_ratio", args.key_compression_ratio},
        {"schedule_blocks", num_blocks},
        {"schedule_group_rows", group_rows},
        {"schedule_groups", num_groups},
        {"schedule_max_bands", max_bands},
        {"schedule_units", band_count},
        {"schedule_cols", cols_used}};
    KernelSpec::CompileTimeArgs reader_ct = common_ct;
    reader_ct["k_mcast_on"] = k_mcast_on;
    reader_ct["q_mcast_on"] = q_mcast_on;
    reader_ct["fuse_single"] = fuse_single;
    reader_ct["fused_stream_k"] = fused_stream_k;
    reader_ct["synthesize_gate"] = args.synthesize_gate;  // fill cb_w with gate_scale in L1 vs read DRAM
    reader_ct["gate_scale_bits"] = gate_scale_bits;
    reader_ct["block_cyclic"] = args.has_block_cyclic();
    reader_ct["bc_chunk_local"] = bc_chunk_local;
    reader_ct["bc_sp"] = bc_sp;
    reader_ct["bc_shard_stride_gap"] = bc_shard_stride_gap;
    reader_ct["bc_slab_stride_gap"] = bc_slab_stride_gap;
    KernelSpec::CompileTimeArgs compute_ct = common_ct;
    compute_ct["heads_per_dest_pass"] = qk_subblock_h;
    compute_ct["qk_batch_heads"] = qk_batch_heads;  // head tiles per matmul/mul phase chunk
    compute_ct["qk_col_batch"] = qk_col_batch;      // k-columns batched per mode switch in the full-strip path
    compute_ct["apply_relu"] = args.apply_relu;     // 1 = relu(q.kT) (DSA/GLM), 0 = raw q.kT (M3)
    compute_ct["fuse_single"] = fuse_single;
    compute_ct["fused_stream_k"] = fused_stream_k;  // fused: incremental k wait (stream) vs whole-chunk

    const KernelSpec reader{
        .unique_id = READER,
        .source = kReaderSource,
        .dfb_bindings = std::move(reader_dfbs),
        .semaphore_bindings = std::move(semaphore_bindings),
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = Q, .accessor_name = "q"},
             TensorBinding{.tensor_parameter_name = K, .accessor_name = "k"},
             TensorBinding{.tensor_parameter_name = W, .accessor_name = "w"}},
        .compile_time_args = std::move(reader_ct),
        .runtime_arg_schema =
            {.runtime_arg_names = {"core_id"},
             .common_runtime_arg_names = {"batch_offset", "kv_len"},
             .common_runtime_array_args =
                 {ArrayArgDecl{.name = "mcast_x", .size = cols_used},
                  ArrayArgDecl{.name = "mcast_y", .size = rows_used}}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    const KernelSpec writer{
        .unique_id = WRITER,
        .source = kWriterSource,
        .dfb_bindings = std::move(writer_dfbs),
        .scratchpad_bindings = std::move(writer_scratchpads),
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUT, .accessor_name = "out"}},
        .compile_time_args = common_ct,
        .runtime_arg_schema =
            {.runtime_arg_names = {"core_id"},
             .common_runtime_arg_names = {"kv_len", "chunk_start", "straddle_q", "straddle_jump"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    const KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kComputeSource,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfbs),
        .compile_time_args = std::move(compute_ct),
        .runtime_arg_schema =
            {.runtime_arg_names = {"core_id"},
             .common_runtime_arg_names = {"kv_len", "chunk_start", "straddle_q", "straddle_jump"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = math_fidelity,
                .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                .enable_32_bit_dest = fp32_dest_acc_en,
                .double_buffer_dest = !dst_full_sync_en},
    };

    // Physical X per used column and Y per used row, for the multicast rectangles; one core identity per core.
    std::vector<uint32_t> axes;
    append_multicast_axes(axes, phys);
    const std::vector<uint32_t> mcast_x(axes.begin(), axes.begin() + cols_used);
    const std::vector<uint32_t> mcast_y(axes.begin() + cols_used, axes.end());
    KernelRunArgs::RuntimeArgValues core_ids;
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            AddRuntimeArgsForNode(core_ids, CoreCoord{col, row}, {{"core_id", row * cols_used + col}});
        }
    }

    const ProgramSpec spec{
        .name = "indexer_score",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = std::move(dataflow_buffers),
        .semaphores = std::move(semaphores),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {TensorParameter{.unique_id = Q, .spec = q.tensor_spec()},
             TensorParameter{.unique_id = K, .spec = k.tensor_spec()},
             TensorParameter{.unique_id = W, .spec = w.tensor_spec()},
             TensorParameter{.unique_id = OUT, .spec = out.tensor_spec()}},
        .work_units = {WorkUnitSpec{
            .name = "indexer_score", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = core_ranges}},
    };

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    for (const auto& coord : tensor_coords.coords()) {
        ProgramRunArgs run_args = dispatch_run_args(args, tensors, out, coord);
        for (auto& kernel_args : run_args.kernel_run_args) {
            kernel_args.runtime_arg_values = core_ids;
            if (kernel_args.kernel == READER) {
                kernel_args.common_runtime_array_arg_values = {{"mcast_x", mcast_x}, {"mcast_y", mcast_y}};
            }
        }
        artifacts.programs.push_back(
            {.range = ttnn::MeshCoordinateRange(coord), .spec = spec, .run_params = std::move(run_args)});
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs IndexerScoreProgramFactory::override_runtime_arguments(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out,
    const ttnn::MeshCoordinateRange& range) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    return dispatch_run_args(args, tensors, out, range.start_coord());
}

}  // namespace ttnn::operations::experimental::quasar::indexer_score::program
