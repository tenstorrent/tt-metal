// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "indexer_score_program_factory.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-logger/tt-logger.hpp>  // log_info: per-program schedule/mcast summary
#include <tt-metalium/workload/mesh_workload.hpp>
#include "hostdevcommon/kernel_structs.h"  // tt::CBIndex

#include "ttnn/operations/ccl/ccl_common.hpp"  // get_linearized_index_from_physical_coord
#include "kernels/indexer_score_runtime_args.hpp"
#include "indexer_score_host_common.hpp"         // shared causal geometry / device index / persistent-cache args
#include "kernels/indexer_score_cb.hpp"          // shared host/device CB-index argument layout (CbArg)
#include "kernels/indexer_score_work_split.hpp"  // shared host/device causal work-split formula

namespace ttnn::operations::experimental::indexer_score::program {

// Banded-product schedule: the work space (group_count q-row-groups x band_count k-bands) tiles onto a
// rows_used x cols_used core rectangle -- groups -> rows (q/w mcast along a row), bands -> columns (k
// mcast down a column). One cell = one QC x up-to-KC work unit. See indexer_score_work_split.hpp.
IndexerScoreProgramFactory::cached_program_t IndexerScoreProgramFactory::create_at(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinate& coord,
    const tensor_args_t& tensors,
    tensor_return_value_t& out) {
    tt::tt_metal::Program program = tt::tt_metal::CreateProgram(*tensors.q.device());

    const auto& q = tensors.q;
    const auto& k = tensors.k;
    const auto& w = tensors.weights;

    // Inputs and knobs are validated in IndexerScoreDeviceOperation::validate_on_program_cache_miss;
    // here we only derive tile dims.
    const uint32_t Hi = q.logical_shape()[1];
    const uint32_t Sq = q.logical_shape()[2];
    const uint32_t D = q.logical_shape()[3];
    const uint32_t T = k.logical_shape()[2];

    // This device's SP-ring index and chunk_start (tiles), from the coordinate. chunk_t is a compute RUNTIME
    // arg, so the binary is identical across coords and steps. tp_index = its rank along the TP axis
    // (seq_shard_axes[1], the 2D SP×TP query sub-shard); 0 when not sub-sharded or single-device.
    const uint32_t device_index = device_index_for(args, coord, q);
    const uint32_t tp_index = tp_index_for(args, coord, q);
    const auto geom = device_causal_geometry(args, device_index, tp_index, Sq);
    const uint32_t chunk_t = geom.chunk_start_tiles;

    const uint32_t Sqt = Sq / tt::constants::TILE_HEIGHT;
    const uint32_t Tt = T / tt::constants::TILE_WIDTH;
    const uint32_t Dt = D / tt::constants::TILE_WIDTH;

    // Work-unit knobs, converted from elements to tiles / heads.
    const auto& cfg = args.program_config;
    const uint32_t QC = cfg.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t KC = k_chunk_tiles(cfg, Tt, args.block_size);
    // Each of the G output planes reduces Hi/G heads.
    const uint32_t G = args.num_groups;

    // Compute knobs from the resolved config (validate guarantees fp32_dest_acc_en / dst_full_sync_en false).
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(q.device()->arch(), args.compute_kernel_config);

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
    const uint32_t group_phases = group_count / group_rows;

    const CoreRange core_rect(CoreCoord{0, 0}, CoreCoord{cols_used - 1, rows_used - 1});
    const CoreRangeSet core_ranges(core_rect);

    // Physical coords of the used rectangle, indexed [row][col], for the mcast bounding boxes below.
    std::vector<std::vector<CoreCoord>> phys(rows_used, std::vector<CoreCoord>(cols_used));
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            phys[row][col] = q.device()->worker_core_from_logical_core(CoreCoord{col, row});
        }
    }

    // k-mcast shares a block's band-chunk down its group_rows rows; q/w-mcast needs >1 column along a row.
    const uint32_t k_mcast_on = (group_rows > 1) ? 1u : 0u;
    const uint32_t q_mcast_on = (cols_used > 1) ? 1u : 0u;

    // 3 semaphores per active direction: send (receivers ready), recv (sender relays valid in), valid
    // (constant 1). Mirrors SDPA chain_link's handshake.
    const uint32_t k_send_sem = k_mcast_on ? tt::tt_metal::CreateSemaphore(program, core_ranges, 0) : 0;
    const uint32_t k_recv_sem = k_mcast_on ? tt::tt_metal::CreateSemaphore(program, core_ranges, 0) : 0;
    const uint32_t k_valid_sem = k_mcast_on ? tt::tt_metal::CreateSemaphore(program, core_ranges, 1) : 0;
    const uint32_t q_send_sem = q_mcast_on ? tt::tt_metal::CreateSemaphore(program, core_ranges, 0) : 0;
    const uint32_t q_recv_sem = q_mcast_on ? tt::tt_metal::CreateSemaphore(program, core_ranges, 0) : 0;
    const uint32_t q_valid_sem = q_mcast_on ? tt::tt_metal::CreateSemaphore(program, core_ranges, 1) : 0;

    const tt::DataFormat q_fmt = matmul_input_format(q);
    const tt::DataFormat k_fmt = matmul_input_format(k);

    // Continuous CB indices: each make_cb claims the next free index and records it under its CbArg slot.
    // The whole array is forwarded to the kernels (CbArg = shared slot order), so indices can't drift.
    std::array<uint32_t, num_cb_args> cb_id{};
    uint32_t next_cb_index = tt::CBIndex::c_0;
    auto allocate_cb = [&](uint32_t ntiles, tt::DataFormat fmt, uint32_t tile_bytes) {
        const uint32_t idx = next_cb_index++;
        tt::tt_metal::CreateCircularBuffer(
            program,
            core_ranges,
            tt::tt_metal::CircularBufferConfig(ntiles * tile_bytes, {{idx, fmt}}).set_page_size(idx, tile_bytes));
        return idx;
    };
    auto make_cb = [&](uint32_t slot, uint32_t ntiles, tt::DataFormat fmt, uint32_t tile_bytes) {
        cb_id[slot] = allocate_cb(ntiles, fmt, tile_bytes);
    };

    // One-line schedule/mcast summary (per cache miss) for profiling.
    log_debug(
        tt::LogOp,
        "indexer_score schedule: G={} U={} grid={}x{} group_rows={} num_blocks={} rows_used={} cols_used={} "
        "group_phases={} k_mcast={} q_mcast={}",
        group_count,
        band_count,
        grid_x,
        grid_y,
        group_rows,
        num_blocks,
        rows_used,
        cols_used,
        group_phases,
        k_mcast_on,
        q_mcast_on);

    const uint32_t k_cols_per_pass = k_cols_per_pass_for(KC, args.reduce_max && Hi > G);
    make_indexer_cbs(
        make_cb, {Hi, QC, KC, Dt, q_fmt, k_fmt, args.apply_relu, args.block_size, args.key_compression_ratio});
    // chunk_t stays a runtime arg.
    const std::vector<uint32_t> common_ct =
        common_compile_args(cb_id, Hi, Sqt, Tt, Dt, QC, KC, G, args.block_size, args.key_compression_ratio);

    // MSA synthesizes the constant gate in-kernel (no weights tensor / no fill op): the reader fills cb_w
    // with `gate_scale` instead of reading DRAM, and the weights accessor below is the unused q placeholder.
    // Pack the scale into a bf16 pair (two values per word) for the reader's word-wise fill.
    const uint16_t gate_scale_bf16 = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, args.gate_scale) >> 16);
    const uint32_t gate_scale_bits = (static_cast<uint32_t>(gate_scale_bf16) << 16) | gate_scale_bf16;

    // Positional args after the common ones are the TensorAccessors; the fused-only ones get placeholders.
    std::vector<uint32_t> reader_ct = common_ct;
    tt::tt_metal::TensorAccessorArgs(q.mesh_tensor()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(k.mesh_tensor()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(w.mesh_tensor()).append_to(reader_ct);  // q placeholder when synthesize_gate
    const bool has_meta = tensors.has_chunk_start_metadata();
    tt::tt_metal::TensorAccessorArgs(q.mesh_tensor()).append_to(reader_ct);  // local K placeholder
    tt::tt_metal::TensorAccessorArgs(has_meta ? tensors.chunk_start_idx_tensor->mesh_tensor() : q.mesh_tensor())
        .append_to(reader_ct);
    for (int unused = 0; unused < 2; ++unused) {  // cache-slot, real-token end
        tt::tt_metal::TensorAccessorArgs(q.mesh_tensor()).append_to(reader_ct);
    }
    std::vector<uint32_t> writer_ct = common_ct;
    tt::tt_metal::TensorAccessorArgs(out.mesh_tensor()).append_to(writer_ct);
    tt::tt_metal::TensorAccessorArgs(out.mesh_tensor()).append_to(writer_ct);  // block maxima off: placeholder accessor
    const std::vector<uint32_t>& compute_ct = common_ct;

    IndexerKernelArgs kernel_args;
    if (has_meta) {
        kernel_args.metadata_mode = true;
        kernel_args.meta_rt_base = indexer_common::reader::ChunkMetadata;
        kernel_args.cb_meta_derived = allocate_cb(1, tt::DataFormat::UInt32, metadata_page_bytes);
        kernel_args.cb_meta_writer = allocate_cb(1, tt::DataFormat::UInt32, metadata_page_bytes);
        kernel_args.meta_sq = Sq;
        kernel_args.meta_rotation_exact = rotation_exact_sp_geometry(args);
        kernel_args.meta_key_stripe_split = args.key_stripe_split;
    }
    kernel_args.schedule_blocks = num_blocks;
    kernel_args.schedule_group_rows = group_rows;
    kernel_args.schedule_groups = group_phases;
    kernel_args.schedule_units = band_count;
    kernel_args.schedule_cols = cols_used;
    kernel_args.apply_relu = args.apply_relu;
    kernel_args.reduce_max = args.reduce_max;
    kernel_args.k_cols_per_pass = k_cols_per_pass;
    // row-major page = one output row: T scores, or T / block_size block-scores when pooling.
    kernel_args.out_page_bytes = (args.block_size ? T / args.block_size : T) * out.element_size();
    kernel_args.k_mcast = k_mcast_on;
    kernel_args.q_mcast = q_mcast_on;
    kernel_args.k_send_sem = k_send_sem;
    kernel_args.k_recv_sem = k_recv_sem;
    kernel_args.k_valid_sem = k_valid_sem;
    kernel_args.q_send_sem = q_send_sem;
    kernel_args.q_recv_sem = q_recv_sem;
    kernel_args.q_valid_sem = q_valid_sem;
    kernel_args.synthesize_gate = args.synthesize_gate;
    kernel_args.gate_scale_bits = gate_scale_bits;
    kernel_args.block_cyclic = block_cyclic_compile_args(args, Tt);
    const auto named = kernel_args.named();
    const std::unordered_map<std::string, uint32_t> named_args(named.begin(), named.end());
    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/indexer_score/device/kernels/";
    auto reader_id = tt::tt_metal::CreateKernel(
        program,
        kdir + "reader_indexer_score.cpp",
        core_ranges,
        tt::tt_metal::ReaderDataMovementConfig(reader_ct, {}, named_args));
    auto writer_id = tt::tt_metal::CreateKernel(
        program,
        kdir + "writer_indexer_score.cpp",
        core_ranges,
        tt::tt_metal::WriterDataMovementConfig(writer_ct, {}, named_args));
    auto compute_id = tt::tt_metal::CreateKernel(
        program,
        kdir + "compute_indexer_score.cpp",
        core_ranges,
        tt::tt_metal::ComputeConfig{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .dst_full_sync_en = dst_full_sync_en,
            .math_approx_mode = math_approx_mode,
            .compile_args = compute_ct,
            .named_compile_args = named_args});

    // One core identity per kernel; geometry and multicast axes are shared.
    // Indexed-cache k page offset + valid kv_len, baked at miss and re-applied each dispatch (both hash-excluded).
    const auto [k_batch_page_offset, kv_len_tiles] = persistent_cache_args(args, k);
    std::vector<uint32_t> reader_values(indexer_common::reader::Count, 0u);
    const std::array<uint32_t, 6> reader_prefix = {
        q.mesh_buffer().address(),
        k.mesh_buffer().address(),
        w.mesh_buffer().address(),
        0u,
        k_batch_page_offset,
        kv_len_tiles};
    std::copy(reader_prefix.begin(), reader_prefix.end(), reader_values.begin());
    if (has_meta) {
        reader_values[indexer_common::reader::ChunkMetadata] = tensors.chunk_start_idx_tensor->mesh_buffer().address();
        reader_values[indexer_common::reader::DeviceIndex] = device_index;
        reader_values[indexer_common::reader::TpIndex] = tp_index;
    }
    append_multicast_axes(reader_values, phys);
    tt::tt_metal::SetCommonRuntimeArgs(program, reader_id, reader_values);
    tt::tt_metal::SetCommonRuntimeArgs(
        program,
        compute_id,
        {kv_len_tiles, chunk_t, geom.straddle_q_tile, geom.straddle_jump_tiles, /*BlockMaxFrom*/ 0u});
    tt::tt_metal::SetCommonRuntimeArgs(
        program,
        writer_id,
        {out.mesh_buffer().address(),
         kv_len_tiles,
         chunk_t,
         geom.straddle_q_tile,
         geom.straddle_jump_tiles,
         /*BlockMaxFrom*/ 0u});
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            const CoreCoord core{col, row};
            const std::vector<uint32_t> runtime{row * cols_used + col};
            tt::tt_metal::SetRuntimeArgs(program, reader_id, core, runtime);
            tt::tt_metal::SetRuntimeArgs(program, compute_id, core, runtime);
            tt::tt_metal::SetRuntimeArgs(program, writer_id, core, runtime);
        }
    }

    return {
        std::move(program),
        IndexerScoreSharedVariables{
            .reader_kernel = reader_id,
            .compute_kernel = compute_id,
            .writer_kernel = writer_id,
            .device_index = device_index,
            .tp_index = tp_index}};
}

IndexerScoreProgramFactory::cached_mesh_workload_t IndexerScoreProgramFactory::create_mesh_workload(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensors,
    tensor_return_value_t& out) {
    tt::tt_metal::distributed::MeshWorkload mesh_workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    // One program per coordinate (each device derives its own chunk_start); a single device loops once at index 0.
    for (const auto& range : tensor_coords.ranges()) {
        for (const auto& coord : range) {
            const ttnn::MeshCoordinateRange single{coord, coord};
            auto cached = create_at(args, coord, tensors, out);
            shared_variables[single] = cached.shared_variables;
            mesh_workload.add_program(single, std::move(cached.program));
        }
    }
    return cached_mesh_workload_t{std::move(mesh_workload), std::move(shared_variables)};
}

void IndexerScoreProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out) {
    // Re-apply all hash-excluded runtime values on a hit: buffer addresses, cache_batch_idx / kv_len, and
    // chunk_start (per-coordinate, from the stored device_index).
    const uint32_t Sq = tensors.q.logical_shape()[2];
    const auto [k_batch_page_offset, kv_len_tiles] = persistent_cache_args(args, tensors.k);
    // Refresh the uniform reader block once per dispatch, then copy it to each program.
    // Copy only the prefix. DeviceIndex and TpIndex are per-coordinate constants.
    const std::array<uint32_t, indexer_common::reader::DeviceIndex> reader_values = {
        tensors.q.mesh_buffer().address(),
        tensors.k.mesh_buffer().address(),
        tensors.weights.mesh_buffer().address(),
        0u,
        k_batch_page_offset,
        kv_len_tiles,
        0u,
        tensors.has_chunk_start_metadata() ? tensors.chunk_start_idx_tensor->mesh_buffer().address() : 0u};
    const uint32_t out_address = out.mesh_buffer().address();
    for (auto& [range, shared] : cached.shared_variables) {
        auto& program = cached.workload.get_programs().at(range);
        auto& reader_args = tt::tt_metal::GetCommonRuntimeArgs(program, shared.reader_kernel);
        auto& compute_args = tt::tt_metal::GetCommonRuntimeArgs(program, shared.compute_kernel);
        auto& writer_args = tt::tt_metal::GetCommonRuntimeArgs(program, shared.writer_kernel);
        const auto geom = device_causal_geometry(args, shared.device_index, shared.tp_index, Sq);
        const std::array<uint32_t, indexer_common::compute::Count> causal_values = {
            kv_len_tiles, geom.chunk_start_tiles, geom.straddle_q_tile, geom.straddle_jump_tiles, /*BlockMaxFrom*/ 0u};
        std::copy(reader_values.begin(), reader_values.end(), reader_args.data());
        std::copy(causal_values.begin(), causal_values.end(), compute_args.data());
        writer_args[indexer_common::writer::Output] = out_address;
        std::copy(causal_values.begin(), causal_values.end(), writer_args.data() + indexer_common::writer::KvLength);
    }
}

}  // namespace ttnn::operations::experimental::indexer_score::program
