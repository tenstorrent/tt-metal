// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/experimental/ccl/composite_common.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"
#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/strided_reduce_scatter_async_op_device_operation_types.hpp"
#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/strided_reduce_scatter_ring_program_factory.hpp"
#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/kernels/strided_reduce_scatter_runtime_args.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/sharding_addrgen_helper.hpp"
#include "ttnn/operations/math.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "ttnn/operations/ccl/common/host/ccl_command_stream_builders.hpp"

#include "ttnn/operations/ccl/common/uops/command_lowering.hpp"

#include "ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "ttnn/operations/ccl/common/host/command_backend_runtime_args_overrider.hpp"

#include <cstring>
#include <sstream>
#include <type_traits>
#include <ranges>
#include <optional>

using namespace tt::constants;
using namespace tt::tt_metal;

// Import types from the new TMP pattern
using ttnn::operations::experimental::ccl::strided_reduce_scatter_async::detail::StridedReduceScatterProgramArtifacts;

namespace ttnn {

using namespace ccl;
using ttnn::experimental::ccl::append_fabric_mux_connection_ct_args;
using ttnn::experimental::ccl::append_fabric_mux_connection_rt_args;

KernelDescriptor::Defines kernel_defines(const std::map<std::string, std::string>& defines) {
    return {defines.begin(), defines.end()};
}

void push_scratch_cb(
    ProgramDescriptor& program,
    const CoreRangeSet& cores,
    uint32_t cb_index,
    uint32_t total_size,
    tt::DataFormat df,
    uint32_t page_size) {
    program.cbs.push_back(CBDescriptor{
        .total_size = total_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_index),
            .data_format = df,
            .page_size = page_size,
        }},
    });
}

namespace {
uint32_t addcmul_scalar_bits(std::optional<float> scalar) {
    uint32_t bits = 0;
    if (scalar.has_value()) {
        std::memcpy(&bits, &scalar.value(), sizeof(bits));
    }
    return bits;
}

// An absent optional buffer takes the 0 the kernels expect, not a null binding.
void push_optional_buffer(KernelDescriptor::RTArgList& args, Buffer* buffer) {
    if (buffer != nullptr) {
        args.push_back(buffer);
    } else {
        args.push_back(0u);
    }
}
}  // namespace

bool ring_pair_share_neighbour(
    uint32_t ring_size, std::optional<MeshCoordinate>& forward_coord, std::optional<MeshCoordinate>& backward_coord) {
    // get_boundary_mode gives a 2-device axis no wrap-around (ccl_common.cpp), so a pair has exactly one neighbour.
    if (ring_size != 2 || forward_coord.has_value() == backward_coord.has_value()) {
        return false;
    }
    if (forward_coord.has_value()) {
        backward_coord = forward_coord;
    } else {
        forward_coord = backward_coord;
    }
    return true;
}

uint32_t ring_pair_mux_link(const std::vector<uint32_t>& pair_links, uint32_t link, bool forward, uint32_t num_links) {
    TT_FATAL(
        2 * num_links <= pair_links.size(),
        "A 2-device ring pair runs each direction on its own links: num_links {} needs {} links, the pair has {}",
        num_links,
        2 * num_links,
        pair_links.size());
    return pair_links[forward ? link : link + num_links];
}

/**
 * Strided Ring Reduce-Scatter
 *
 * Overview:
 *   A variant of bidirectional ring reduce-scatter where the input matrix is
 *   reduced in small portions called "chunks" rather than full slices. Each chunk
 *   corresponds to a strided block subrow of the minimal_matmul output. The purpose
 *   is to let the reduce-scatter fire as soon as the preceding matmul produces each
 *   chunk, overlapping communication with computation, rather than waiting for the
 *   full matmul to complete.
 *
 * Input / output:
 *   Each device holds one matrix of shape [B, 1, M, N] (one per batch element).
 *   The result is the element-wise sum of all devices' matrices, scattered along
 *   dim 3 (width) so each device keeps a reduced [B, 1, M, slice_Wt] portion
 *   where slice_Wt = N / ring_size.
 *
 * Data layout and naming (matmul output = RS input):
 *
 *   The matmul distributes work across a core grid (mm_cores_x × mm_cores_y).
 *   Each core computes a "full block" (N_full_block_wt wide, mm_block_ht * mm_M_unit_blocks_per_core
 *   tall in tiles), producing it in unit matmul blocks of (mm_block_ht × mm_block_wt)
 *   in block-row-major order. The full output matrix is tiled as:
 *
 *     ┌──────────────────── N (= ring_size × slice_Wt) ───────────────────┐
 *     │ N_full_block_wt  N_full_block_wt                                  │
 *     │◄───────────────►◄───────────────►                                 │
 *     │ ┌─────┬─────┐   ┌─────┬─────┐      ...   (mm_cores_x columns)     │
 *     │ │ u0  │ u1  │   │ u0  │ u1  │                                     │
 *     │ ├─────┼─────┤   ├─────┼─────┤   ◄── each unit matmul block is     │
 *     │ │ u2  │ u3  │   │ u2  │ u3  │       mm_block_ht × mm_block_wt     │
 *     │ ├─────┼─────┤   ├─────┼─────┤                                     │
 *     │ │ ... │ ... │   │ ... │ ... │       (mm_cores_y rows of full blks)│
 *     │ └─────┴─────┘   └─────┴─────┘                                     │
 *     │                                                                   │
 *     │ ◄── slice 0 ──► ◄── slice 1 ──►  ...  ◄── slice R-1 ──►           │
 *     └───────────────────────────────────────────────────────────────────┘
 *                             M rows (tile height)
 *
 *   Note: slice boundaries need not align with full block boundaries (see
 *   "Non-aligned case" below).
 *
 * Chunks:
 *   Each chunk is a strided block subrow: the collection of unit matmul blocks
 *   at the same column position across all MM cores. Chunk width is a
 *   hyperparameter (chunk_width_in_mm_blocks × mm_block_wt tiles). A chunk
 *   becomes ready for reduce-scatter the moment all matmul cores have finished
 *   writing the corresponding unit blocks.
 *
 * Chunk-based iteration (pseudocode):
 *
 *     for each batch b:
 *       for m_block_iter in 0 .. mm_M_unit_blocks_per_core-1:
 *         for chunk_idx in 0 .. chunks_per_mm_N_full_block-1:
 *           [wait for matmul to signal this chunk is ready]
 *           perform a full bidirectional ring reduce-scatter of the chunk
 *
 * Bidirectional ring reduce-scatter (per chunk):
 *   There are ring_size steps (i = 0 .. ring_size-1). In step 0, each device
 *   reads a slice of its own input. In steps 1..ring_size-1, each device
 *   receives partial results from its neighbor (via the intermediate buffer),
 *   reduces them with the local input slice, and forwards the result onward.
 *   The final step writes the fully reduced chunk to the output tensor.
 *
 *   Workers are split into forward and backward directions, with
 *   num_workers_per_direction workers in each. Within a chunk, tiles are
 *   partitioned across both directions using a striped scheme with stride
 *   2 * num_workers:
 *
 *     backward worker k  →  tiles k, k + 2*W, k + 4*W, ...
 *     forward  worker k  →  tiles k+W, k + 3*W, k + 5*W, ...   (W = num_workers)
 *
 *   Concretely, each group of 2*W consecutive tiles is split in half: the first
 *   W tiles go to backward workers 0..W-1, the next W tiles go to forward
 *   workers 0..W-1.
 *
 *   Workers with the same ID (and same direction) on different devices handle
 *   the same tile positions, so the ring reduce correctly accumulates partial
 *   results without any tile remapping between hops.
 *
 * Kernel workflow and circular buffer (CB) communication:
 *
 *   Each worker core runs three kernels: reader, compute, and writer.
 *
 *   Ring step 0 (no reduction needed):
 *     Reader ──[reader_output_cb]──► Writer
 *     The reader loads tiles from the input tensor directly into reader_output_cb.
 *     The writer consumes reader_output_cb and sends tiles to the intermediate
 *     buffer on the neighboring device via fabric, then signals the neighbor's
 *     reader with an "intermediate ready" semaphore increment.
 *
 *   Ring steps 1 .. ring_size-2 (intermediate reduction):
 *     Reader ──[input_cb]──────► Compute ──[output_cb]──► Writer
 *     Reader ──[intermediate_cb]──┘
 *     The reader waits for the "intermediate ready" semaphore from the previous
 *     device, then loads the local input slice into input_cb and the intermediate
 *     buffer into intermediate_cb. The compute kernel reduces them (add_tiles)
 *     and pushes the result into output_cb. The writer sends the result to the
 *     next device's intermediate buffer and signals "intermediate ready".
 *
 *   Ring step ring_size-1 (final reduction):
 *     Same as above, but the writer writes the reduced result to the local
 *     output tensor instead of sending it to the neighbor.
 *
 * Synchronization:
 *   Within a batch, cross-device synchronization is handled entirely by the
 *   "intermediate ready" semaphores — no costly global barriers are needed.
 *   Between batches, a barrier ensures all writers have finished before any
 *   device reuses its intermediate buffer (which holds only one batch element).
 *
 * Non-aligned cases:
 *   - If mm_cores_y does not divide slice_Ht, the last unit block per full block
 *     may contain "ghost tiles" (rows beyond slice_Ht). These are skipped via
 *     bounds checks in the reader/writer kernels.
 *   - If slice_Wt is not divisible by N_full_block_wt, a slice may straddle
 *     full block boundaries. The kernel iterates over all encapsulating full
 *     blocks but skips tiles outside the slice.
 *
 * Row scatter (dim 2, fused matmul only, RS_SCATTER_ROWS):
 *   A single [1, 1, M, N] matrix; device d keeps rows d * M / ring_size ... of the
 *   sum, all columns. The chunk iteration is the same; within a chunk, slice s is
 *   the chunk's tiles in every full block column whose rows fall in slice s,
 *   taken from the MM core rows that hold them (rows of those cores outside the
 *   slice are ghost tiles).
 *
 * Fusion signaling (MM -> RS):
 *   The matmul dataflow kernel responsible for writing output on each core
 *   (either dm_in0_sender.cpp or dm_in1_sender_out.cpp) increments a semaphore on the RS
 *   reader cores each time it finishes writing a unit block (after a cross-core
 *   synchronization delay to account for varying write latencies). The RS reader
 *   waits on this semaphore (noc_semaphore_wait_min) before processing each chunk.
 *
 *   RS -> next op: The RS writer can optionally signal a downstream op
 *   (fused_op_signaler) after completing its ring iterations.
 */
StridedReduceScatterProgramArtifacts build_ring_strided_reduce_scatter_async_program_artifacts(
    tt::tt_metal::ProgramDescriptor& program,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_neighbour,
    const std::optional<MeshCoordinate>& backward_neighbour,
    Tensor& output_tensor,
    const uint32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<experimental::ccl::StridedReduceScatterFusedOpSignaler>& mm_fused_op_signaler,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    std::optional<uint32_t> mm_cores_y,
    uint32_t mm_block_ht,
    uint32_t mm_block_wt,
    std::optional<uint32_t> mm_N_full_block_wt,
    std::optional<uint32_t> chunk_width_in_mm_blocks,
    std::optional<uint32_t> mm_window_blocks,
    std::optional<uint32_t> mm_logical_Ht,
    const std::optional<const Tensor>& mm_credit_counters,
    std::optional<float> fused_ternary_scalar,
    const std::optional<const Tensor>& addcmul_input_tensor1,
    const std::optional<const Tensor>& addcmul_input_tensor2,
    const std::optional<const Tensor>& mm_progress_counters) {
    auto* mesh_device = input_tensor.device();
    std::optional<MeshCoordinate> forward_coord = forward_neighbour;
    std::optional<MeshCoordinate> backward_coord = backward_neighbour;
    const bool pair_shared_neighbour = ring_pair_share_neighbour(ring_size, forward_coord, backward_coord);
    [[maybe_unused]] bool is_first_chip = ring_index == 0;
    [[maybe_unused]] bool is_last_chip = ring_index == ring_size - 1;

    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    bool fuse_op = fused_op_signaler.has_value();

    // op hyperparams
    uint32_t num_directions_per_link = 2;
    uint32_t num_mux_cores_per_direction_per_link = 1;
    uint64_t input_data_size_bytes = input_tensor.mesh_buffer().device_local_size();
    uint32_t num_workers_per_direction =
        num_workers_per_direction_opt.value_or(ttnn::experimental::ccl::reduce_scatter_default_workers(
            *mesh_device,
            sub_device_id,
            topology,
            input_data_size_bytes,
            num_links,
            ring_size,
            num_directions_per_link,
            num_mux_cores_per_direction_per_link,
            core_grid_offset));
    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);
    uint32_t num_buffers_full_size_channels = num_buffers_per_channel.value_or(1);

    uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);

    // Get OP Config, topology config
    uint32_t page_size = static_cast<uint32_t>(input_tensor.mesh_buffer().page_size());
    auto [unicast_forward_args, unicast_backward_args] = ccl::get_forward_backward_line_unicast_configuration(
        sender_device_coord, forward_coord, backward_coord, mesh_device);
    auto [mcast_forward_args, mcast_backward_args] = ccl::get_forward_backward_line_mcast_configuration(
        sender_device_coord, forward_coord, backward_coord, ring_size - 1, ring_size - 1, mesh_device);

    const auto [all_core_range, all_cores] =
        choose_worker_cores(num_links, num_cores_per_link, mesh_device, sub_device_id, core_grid_offset);

    const auto mux_connection_valid = [&backward_coord, &forward_coord](const uint32_t dir) {
        return (!dir && backward_coord.has_value()) || (dir && forward_coord.has_value());
    };

    std::vector<CoreRange> sender_worker_core_ranges;
    sender_worker_core_ranges.reserve(num_links * num_directions_per_link * num_workers_per_direction);
    std::vector<CoreRange> mux_core_ranges;
    mux_core_ranges.reserve(num_links * num_directions_per_link);
    std::vector<CoreRange> termination_master_core_ranges;
    termination_master_core_ranges.reserve(num_links * num_directions_per_link);
    uint32_t core_id = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const auto& mux_core = all_cores[core_id++];
            if (mux_connection_valid(dir)) {
                mux_core_ranges.emplace_back(mux_core);
            }

            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                const auto& worker_core = all_cores[core_id++];
                sender_worker_core_ranges.emplace_back(worker_core);

                if (worker == 0) {
                    termination_master_core_ranges.emplace_back(worker_core);
                }
            }
        }
    }
    CoreRangeSet sender_worker_core_range_set = CoreRangeSet(sender_worker_core_ranges);
    CoreRangeSet mux_core_range_set = CoreRangeSet(mux_core_ranges);

    // Tensor Info
    const auto& input_tensor_shape = input_tensor.padded_shape();
    TT_FATAL(
        !(input_tensor_shape[-2] % tt::constants::TILE_HEIGHT),
        "Input tensor height ({}) must be divisible by tile height ({}).",
        input_tensor_shape[-2],
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        !(input_tensor_shape[-1] % tt::constants::TILE_WIDTH),
        "Input tensor width ({}) must be divisible by tile width ({}).",
        input_tensor_shape[-1],
        tt::constants::TILE_WIDTH);

    const auto [normalized_dim, input_tensor_C, input_tensor_B] =
        (input_tensor_shape.rank() == 2)
            ? ttnn::experimental::ccl::reduce_scatter_map_2d_to_4d(dim)
            : ttnn::experimental::ccl::reduce_scatter_map_nd_to_4d(input_tensor_shape, dim);
    // Dim 2 (rows) is the fused matmul's row scatter: one [1, 1, M, N] matrix, each device keeping M / ring_size rows.
    const bool scatter_rows = normalized_dim == 2;
    TT_FATAL(
        normalized_dim == 3 || (scatter_rows && mm_fused_op_signaler.has_value() && input_tensor_B == 1 &&
                                input_tensor_C == 1 && !fused_ternary_scalar.has_value()),
        "strided_reduce_scatter_async ring implementation scatters on dim 3 (width), or on dim 2 (rows) for a fused "
        "matmul's single [1, 1, M, N] output without the fused addcmul; got dim {}",
        normalized_dim);
    // When the fused matmul hands its output over through a rolling L1 window, the input tensor is
    // only mm_window_blocks M blocks tall, so its height describes the window, not the data being
    // reduce-scattered. Take the true height from mm_logical_Ht in that case; the tensor is still the
    // right thing to build the TensorAccessor from, since the reader remaps rows into the window.
    const uint32_t input_tensor_Ht = mm_logical_Ht.value_or(input_tensor_shape[-2] / tt::constants::TILE_HEIGHT);
    const uint32_t input_tensor_Wt = input_tensor_shape[-1] / tt::constants::TILE_WIDTH;

    const uint32_t slice_C = input_tensor_C;
    const uint32_t slice_Ht = input_tensor_Ht;
    // A row slice spans the full width.
    const uint32_t slice_Wt = scatter_rows ? input_tensor_Wt : input_tensor_Wt / ring_size;

    // MM blocking parameters
    const uint32_t mm_block_ht_val = mm_block_ht;
    const uint32_t mm_block_wt_val = mm_block_wt;
    const uint32_t mm_cores_y_val = mm_cores_y.value_or(tt::div_up(slice_Ht, mm_block_ht_val));
    const uint32_t mm_N_full_block_wt_val = mm_N_full_block_wt.value_or(slice_Wt);

    const uint32_t chunk_width_in_mm_blocks_val =
        chunk_width_in_mm_blocks.value_or(tt::div_up(mm_N_full_block_wt_val, mm_block_wt_val));
    const uint32_t chunk_width_in_tiles_val = chunk_width_in_mm_blocks_val * mm_block_wt_val;
    const uint32_t chunks_per_mm_N_full_block_val = tt::div_up(mm_N_full_block_wt_val, chunk_width_in_tiles_val);

    // slice_Ht is the kernels' one length word (a common runtime arg); the per-core row split, the
    // M block count and the batch page counts are derived from it on device.

    // scatter-write supports up to 4 distinct noc addresses per packet
    uint32_t max_target_noc_addresses_per_packet = 4;

    // L1 Scratch CB Creation
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    uint32_t l1_scratch_cb_page_size_bytes = page_size;
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_cb_page_size_bytes;
    uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);
    uint32_t tile_granularity = num_tiles_to_write_per_packet < 4 ? 4 * num_tiles_to_write_per_packet : 8;
    uint32_t cb_num_pages = 3 * tile_granularity;  // triple buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    uint32_t input_cb_index = tt::CB::c_in0;
    push_scratch_cb(
        program,
        sender_worker_core_range_set,
        input_cb_index,
        cb_num_pages * l1_scratch_cb_page_size_bytes,
        df,
        l1_scratch_cb_page_size_bytes);
    uint32_t intermediate_cb_index = tt::CB::c_in1;
    push_scratch_cb(
        program,
        sender_worker_core_range_set,
        intermediate_cb_index,
        cb_num_pages * l1_scratch_cb_page_size_bytes,
        df,
        l1_scratch_cb_page_size_bytes);
    uint32_t reader_output_cb_index = tt::CB::c_in2;
    push_scratch_cb(
        program,
        sender_worker_core_range_set,
        reader_output_cb_index,
        cb_num_pages * l1_scratch_cb_page_size_bytes,
        df,
        l1_scratch_cb_page_size_bytes);
    uint32_t compute_output_cb_index = tt::CB::c_in3;
    push_scratch_cb(
        program,
        sender_worker_core_range_set,
        compute_output_cb_index,
        cb_num_pages * l1_scratch_cb_page_size_bytes,
        df,
        l1_scratch_cb_page_size_bytes);

    // Addcmul fused CBs (only created when fused_ternary_scalar is provided).
    // c_in4 = addcmul_temp (acc result before ternary ops), c_in5 = residual a, c_in6 = gate b.
    const bool fuse_rs_addcmul =
        fused_ternary_scalar.has_value() && addcmul_input_tensor1.has_value() && addcmul_input_tensor2.has_value();
    uint32_t addcmul_temp_cb_index = tt::CB::c_in4;
    uint32_t addcmul_a_cb_index = tt::CB::c_in5;
    uint32_t addcmul_b_cb_index = tt::CB::c_in6;
    if (fuse_rs_addcmul) {
        // Temp CB needs double capacity for the in-place mul-then-repack pattern.
        push_scratch_cb(
            program,
            sender_worker_core_range_set,
            addcmul_temp_cb_index,
            2 * cb_num_pages * l1_scratch_cb_page_size_bytes,
            df,
            l1_scratch_cb_page_size_bytes);
        push_scratch_cb(
            program,
            sender_worker_core_range_set,
            addcmul_a_cb_index,
            cb_num_pages * l1_scratch_cb_page_size_bytes,
            df,
            l1_scratch_cb_page_size_bytes);
        push_scratch_cb(
            program,
            sender_worker_core_range_set,
            addcmul_b_cb_index,
            cb_num_pages * l1_scratch_cb_page_size_bytes,
            df,
            l1_scratch_cb_page_size_bytes);
    }

    [[maybe_unused]] bool input_is_sharded = input_tensor.is_sharded();  // input always via TensorAccessorArgs
    bool intermediate_is_sharded = intermediate_tensor.is_sharded();
    bool output_is_sharded = output_tensor.is_sharded();

    std::map<std::string, std::string> reader_compute_defines;
    std::map<std::string, std::string> writer_compute_defines;
    std::map<std::string, std::string> reduce_compute_defines;

    // The input (MM output) is always fed through TensorAccessorArgs (below)
    if (intermediate_is_sharded) {
        reader_compute_defines["INTERMEDIATE_IS_SHARDED"] = "1";
        writer_compute_defines["INTERMEDIATE_IS_SHARDED"] = "1";
    }
    if (output_is_sharded) {
        writer_compute_defines["OUTPUT_IS_SHARDED"] = "1";
    }
    if (scatter_rows) {
        reader_compute_defines["RS_SCATTER_ROWS"] = "1";
        writer_compute_defines["RS_SCATTER_ROWS"] = "1";
        reduce_compute_defines["RS_SCATTER_ROWS"] = "1";
    }
    if (fuse_rs_addcmul) {
        reader_compute_defines["FUSE_RS_ADDCMUL"] = "1";
        reduce_compute_defines["FUSE_RS_ADDCMUL"] = "1";
        // Non-broadcast gate: b has full rows (per-token), element-wise multiply.
        // Broadcast gate: b has 1 row per tile, broadcast across acc's rows.
        auto b_logical_shape = addcmul_input_tensor2->logical_shape();
        if (b_logical_shape[-2] <= 1) {
            reader_compute_defines["ADDCMUL_B_BROADCAST"] = "1";
            reduce_compute_defines["ADDCMUL_B_BROADCAST"] = "1";
        }
    }

    // KERNEL CREATION
    std::vector<size_t> mux_termination_signal_addresses;
    if (fuse_op) {
        fused_op_signaler->init_reduce_scatter(program, mesh_device, sender_worker_core_range_set);
    }
    bool fuse_mm_op = mm_fused_op_signaler.has_value();
    // Per-core MM signaling: L1 array of per-MM-core progress counters, one row per RS worker core
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> mm_progress_counters_buffer;
    uint32_t captured_mm_progress_counters_addr = 0;
    if (fuse_mm_op) {
        mm_fused_op_signaler->init_strided_reduce_scatter(program, mesh_device, sender_worker_core_range_set);
        reader_compute_defines["FUSE_MM_OP_SIGNALER"] = "1";

        // The counter array: one shard (row) per RS worker core, sized to the full device compute grid
        const auto mm_grid = mesh_device->compute_with_storage_grid_size();
        const uint32_t num_mm_core_slots = mm_grid.x * mm_grid.y;
        const uint32_t counters_row_bytes = num_mm_core_slots * sizeof(uint32_t);

        if (mm_progress_counters.has_value()) {
            // Caller-owned array, shared across programs
            const auto& counters = mm_progress_counters.value();
            const auto& counters_shard_spec = counters.memory_config().shard_spec();
            TT_FATAL(
                counters.memory_config().buffer_type() == tt::tt_metal::BufferType::L1 &&
                    counters_shard_spec.has_value(),
                "mm_progress_counters must be an L1 sharded tensor so that its row lands at the same "
                "local address on every RS worker core");
            TT_FATAL(
                counters_shard_spec->grid.contains(sender_worker_core_range_set),
                "mm_progress_counters is sharded over {} which does not cover the RS worker cores {}",
                counters_shard_spec->grid.str(),
                sender_worker_core_range_set.str());
            const uint32_t provided_row_bytes = counters_shard_spec->shape[1] * counters.element_size();
            TT_FATAL(
                provided_row_bytes >= counters_row_bytes,
                "mm_progress_counters provides {} B per core but the MM grid needs {} slots ({} B)",
                provided_row_bytes,
                num_mm_core_slots,
                counters_row_bytes);
            mm_fused_op_signaler->mm_progress_counters_buffer = counters.buffer();
            mm_fused_op_signaler->mm_progress_counters_addr =
                static_cast<uint32_t>(mm_fused_op_signaler->mm_progress_counters_buffer->address());
        } else {
            // BUILD-VERIFY: this is the ONE tt-metal buffer-API call to confirm against your tree
            const uint32_t num_rs_cores = sender_worker_core_range_set.num_cores();
            const auto counter_shard_spec = tt::tt_metal::ShardSpecBuffer(
                sender_worker_core_range_set,
                {1, num_mm_core_slots},
                tt::tt_metal::ShardOrientation::ROW_MAJOR,
                {1, num_mm_core_slots},
                {num_rs_cores, num_mm_core_slots});
            mm_progress_counters_buffer = tt::tt_metal::distributed::MeshBuffer::create(
                tt::tt_metal::distributed::ReplicatedBufferConfig{.size = num_rs_cores * counters_row_bytes},
                {.page_size = counters_row_bytes,
                 .buffer_type = tt::tt_metal::BufferType::L1,
                 .sharding_args = tt::tt_metal::BufferShardingArgs(
                     counter_shard_spec, tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED)},
                mesh_device);
            // Replicated scratch: the local reference buffer holds the lockstep address on every coordinate.
            mm_fused_op_signaler->mm_progress_counters_buffer = mm_progress_counters_buffer->get_reference_buffer();
            mm_fused_op_signaler->mm_progress_counters_addr =
                static_cast<uint32_t>(mm_fused_op_signaler->mm_progress_counters_buffer->address());
        }
        captured_mm_progress_counters_addr = mm_fused_op_signaler->mm_progress_counters_addr;
    }

    // RS -> MM credits, the return path for the rolling window. One L1 row per MM core holding a
    // monotonic "M blocks consumed" counter per RS reader; the matmul waits on the MINIMUM across
    // readers before recycling a window slot. A single shared counter would not do: readers stripe
    // disjoint tiles and run at different rates, so a fast reader could satisfy a summed total while
    // a slow one still has the block to read. Each reader owns its slot and increments it once per M
    // block, so readers never contend for the same word.
    // HEIGHT_SHARDED over the MM grid => the row is at the same local L1 address on every MM core.
    // Signalling walks an explicit list of MM core NOC coords, mirroring how the matmul signals the
    // RS (OpSignaler::signal_op_per_core) rather than multicasting to a rectangle.
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> rs_credit_counters_buffer;
    const uint32_t num_rs_readers = num_directions_per_link * num_links * num_workers_per_direction;
    uint32_t rs_credit_counters_addr = 0;
    std::vector<CoreCoord> mm_cores_noc;
    uint32_t num_mm_cores = 0;
    uint32_t captured_rs_credit_counters_addr = 0;
    if (mm_window_blocks.has_value()) {
        TT_FATAL(fuse_mm_op, "mm_window_blocks requires the fused matmul path (FUSE_MM_OP_SIGNALER).");
        TT_FATAL(
            input_tensor_B == 1 && slice_C == 1,
            "mm_window_blocks currently assumes B=C=1; the window carries no batch/channel dimension "
            "(got B={}, C={}).",
            input_tensor_B,
            slice_C);

        const uint32_t mm_cores_x_val = tt::div_up(input_tensor_Wt, mm_N_full_block_wt_val);
        num_mm_cores = mm_cores_x_val * mm_cores_y_val;
        const CoreRangeSet mm_core_range_set(
            CoreRange(CoreCoord(0, 0), CoreCoord(mm_cores_x_val - 1, mm_cores_y_val - 1)));
        const uint32_t credit_row_bytes = num_rs_readers * sizeof(uint32_t);
        if (mm_credit_counters.has_value()) {
            // Caller-owned array, shared across programs. Same reasoning as mm_progress_counters:
            // a per-program copy is retained for as long as the program stays cached, and L1 is
            // handed out top-down, so each small permanent block pins the space above it.
            const auto& credits = mm_credit_counters.value();
            const auto& credits_shard_spec = credits.memory_config().shard_spec();
            TT_FATAL(
                credits.memory_config().buffer_type() == tt::tt_metal::BufferType::L1 && credits_shard_spec.has_value(),
                "mm_credit_counters must be an L1 sharded tensor so that its row lands at the same "
                "local address on every matmul core");
            TT_FATAL(
                credits_shard_spec->grid.contains(mm_core_range_set),
                "mm_credit_counters is sharded over {} which does not cover the matmul cores {}",
                credits_shard_spec->grid.str(),
                mm_core_range_set.str());
            const uint32_t provided_row_bytes = credits_shard_spec->shape[1] * credits.element_size();
            TT_FATAL(
                provided_row_bytes >= credit_row_bytes,
                "mm_credit_counters provides {} B per core but the {} RS readers need {} B",
                provided_row_bytes,
                num_rs_readers,
                credit_row_bytes);
            mm_fused_op_signaler->rs_credit_counters_buffer = credits.buffer();
            rs_credit_counters_addr = static_cast<uint32_t>(credits.mesh_buffer().address());
        } else {
            const auto credit_shard_spec = tt::tt_metal::ShardSpecBuffer(
                mm_core_range_set,
                {1, num_rs_readers},
                tt::tt_metal::ShardOrientation::ROW_MAJOR,
                {1, num_rs_readers},
                {num_mm_cores, num_rs_readers});
            rs_credit_counters_buffer = tt::tt_metal::distributed::MeshBuffer::create(
                tt::tt_metal::distributed::ReplicatedBufferConfig{.size = num_mm_cores * credit_row_bytes},
                {.page_size = credit_row_bytes,
                 .buffer_type = tt::tt_metal::BufferType::L1,
                 .sharding_args = tt::tt_metal::BufferShardingArgs(
                     credit_shard_spec, tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED)},
                mesh_device);
            // Same replicated-scratch lookup as the progress counters above.
            mm_fused_op_signaler->rs_credit_counters_buffer = rs_credit_counters_buffer->get_reference_buffer();
            rs_credit_counters_addr = static_cast<uint32_t>(mm_fused_op_signaler->rs_credit_counters_buffer->address());
        }

        // NOC coords of every MM core, in the same row-major order the matmul uses to index its own
        // slot, so a reader can walk them and bump its counter on each.
        mm_cores_noc.reserve(num_mm_cores);
        for (uint32_t y = 0; y < mm_cores_y_val; y++) {
            for (uint32_t x = 0; x < mm_cores_x_val; x++) {
                mm_cores_noc.push_back(mesh_device->worker_core_from_logical_core(CoreCoord(x, y)));
            }
        }

        // Hand the return path to the matmul factory, which builds its program after this one.
        mm_fused_op_signaler->rs_credit_counters_addr = rs_credit_counters_addr;
        mm_fused_op_signaler->num_rs_readers = num_rs_readers;
        mm_fused_op_signaler->mm_window_blocks = mm_window_blocks.value();
        captured_rs_credit_counters_addr = rs_credit_counters_addr;
    }

    // Kernel Runtime Args
    const auto num_full_size_channels = num_workers_per_direction;
    constexpr auto num_header_only_channels = 0;
    const auto buffer_size_bytes_full_size_channel =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    // The mux's map goes in program-local L1 (a circular buffer on the mux cores), so it stays clear of persistent
    // L1 there; its addresses are offsets until the mux publishes the map's base.
    auto mux_kernel_config = tt::tt_fabric::FabricMuxConfig(
        *mesh_device,
        num_full_size_channels,
        num_header_only_channels,
        num_buffers_full_size_channels,
        0,
        buffer_size_bytes_full_size_channel,
        /*base_l1_address=*/0);
    if (!mux_core_range_set.empty()) {
        mux_kernel_config.place_in_program_local_l1(program, mux_core_range_set);
    }

    // Kernel push order is mux, reader, writer, reduce. The fused workload override keys on those indices.
    const auto mux_kernel_id = static_cast<KernelHandle>(program.kernels.size());
    program.kernels.push_back(KernelDescriptor{
        .kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp",
        .core_ranges = mux_core_range_set,
        .compile_time_args = mux_kernel_config.get_fabric_mux_compile_time_args(),
        .opt_level = KernelBuildOptLevel::O3,
        .config =
            DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
            },
    });

    // CT arg indices must match kernel: see minimal_ring_strided_reduce_scatter_async_reader.cpp
    std::vector<uint32_t> sender_reader_compile_args = {
        ring_size,                          // [0]  ring_size
        input_cb_index,                     // [1]  cb_input_id
        intermediate_cb_index,              // [2]  cb_intermediate_id
        reader_output_cb_index,             // [3]  cb_reader_output_id
        tile_granularity,                   // [4]  tile_granularity
        page_size,                          // [5]  page_size
        input_tensor_B,                     // [6]  input_tensor_B
        input_tensor_Wt,                    // [7]  input_tensor_Wt
        slice_C,                            // [8]  slice_C
        slice_Wt,                           // [9]  slice_Wt
        normalized_dim,                     // [10] dim normalized to 4D
        mm_block_ht_val,                    // [11] mm_block_ht
        mm_cores_y_val,                     // [12] mm_cores_y
        mm_N_full_block_wt_val,             // [13] N_full_block_wt
        chunk_width_in_tiles_val,           // [14] chunk_width_in_tiles
        chunks_per_mm_N_full_block_val,     // [15] chunks_per_mm_N_full_block
        mm_block_wt_val,                    // [16] mm_block_wt (used by FUSE_MM_OP_SIGNALER)
        static_cast<uint32_t>(fuse_mm_op),  // [17] fuse_mm_op (consumed via FUSE_MM_OP_SIGNALER define)
        mm_window_blocks.value_or(0),       // [18] mm_window_blocks (0 = whole MM output resident)
    };

    // Input (MM output): always TensorAccessorArgs (handles interleaved AND L1-sharded) so the reader's
    tt::tt_metal::TensorAccessorArgs(input_tensor.mesh_tensor()).append_to(sender_reader_compile_args);
    if (intermediate_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(intermediate_tensor, sender_reader_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(intermediate_tensor.mesh_tensor()).append_to(sender_reader_compile_args);
    }
    // Addcmul tensor accessor CT args (a then b) — appended after intermediate.
    if (fuse_rs_addcmul) {
        sender_reader_compile_args.push_back(addcmul_a_cb_index);
        sender_reader_compile_args.push_back(addcmul_b_cb_index);
        tt::tt_metal::TensorAccessorArgs(addcmul_input_tensor1->mesh_tensor()).append_to(sender_reader_compile_args);
        tt::tt_metal::TensorAccessorArgs(addcmul_input_tensor2->mesh_tensor()).append_to(sender_reader_compile_args);
    }

    std::string sender_reader_kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/ccl/strided_reduce_scatter_async/"
        "device/kernels/minimal_ring_strided_reduce_scatter_async_reader.cpp";

    const auto reader_kernel_id = static_cast<KernelHandle>(program.kernels.size());
    program.kernels.push_back(KernelDescriptor{
        .kernel_source = sender_reader_kernel_path,
        .core_ranges = sender_worker_core_range_set,
        .compile_time_args = std::move(sender_reader_compile_args),
        .defines = kernel_defines(reader_compute_defines),
        .config = ReaderConfigDescriptor{},
    });

    // Common runtime args (strided_reduce_scatter_runtime_args.hpp), pushed in slot order: the per-call
    // values a cache hit patches once per kernel. The caller's semaphores are outside the program hash.
    using ReaderCrta = ttnn::experimental::ccl::strided_reduce_scatter_common_args::Reader;
    static_assert(
        ReaderCrta::slice_Ht == 0 && ReaderCrta::input == 1 && ReaderCrta::intermediate == 2 &&
        ReaderCrta::semaphore_0 == 3 && ReaderCrta::semaphore_1 == 4 && ReaderCrta::addcmul_a == 5 &&
        ReaderCrta::addcmul_b == 6 && ReaderCrta::my_chip_id == 7 && ReaderCrta::count == 8);
    KernelDescriptor::RTArgList reader_common_args;
    reader_common_args.reserve(ReaderCrta::count);
    reader_common_args.push_back(slice_Ht);  // smuggled-rta-ok: runtime row count, re-applied on cache hit
    reader_common_args.push_back(input_tensor.mesh_tensor());
    reader_common_args.push_back(intermediate_tensor.mesh_tensor());
    reader_common_args.push_back(static_cast<uint32_t>(
        semaphore.at(0).address()));  // smuggled-rta-ok: caller semaphore is outside the program hash and
                                      // re-applied on cache hit
    reader_common_args.push_back(static_cast<uint32_t>(
        semaphore.at(1).address()));  // smuggled-rta-ok: caller semaphore is outside the program hash and
                                      // re-applied on cache hit
    push_optional_buffer(reader_common_args, fuse_rs_addcmul ? addcmul_input_tensor1->buffer() : nullptr);
    push_optional_buffer(reader_common_args, fuse_rs_addcmul ? addcmul_input_tensor2->buffer() : nullptr);
    reader_common_args.push_back(ring_index);
    program.kernels[reader_kernel_id].emplace_common_runtime_args(reader_common_args);

    // Writer
    // CT arg indices must match kernel: see minimal_ring_strided_reduce_scatter_async_writer.cpp
    // NOTE: writer does not receive fuse_mm_op; only reader needs to wait on the MM semaphore.
    std::vector<uint32_t> sender_writer_compile_args = {
        ring_size,                       // [0]  ring_size
        compute_output_cb_index,         // [1]  cb_compute_output_id
        reader_output_cb_index,          // [2]  cb_reader_output_id
        tile_granularity,                // [3]  packet_size_in_pages
        page_size,                       // [4]  page_size
        num_tiles_to_write_per_packet,   // [5]  num_tiles_to_write_per_packet
        input_tensor_B,                  // [6]  input_tensor_B
        input_tensor_Wt,                 // [7]  input_tensor_Wt
        slice_C,                         // [8]  slice_C
        slice_Wt,                        // [9]  slice_Wt
        normalized_dim,                  // [10] dim normalized to 4D
        mm_block_ht_val,                 // [11] mm_block_ht
        mm_cores_y_val,                  // [12] mm_cores_y
        mm_N_full_block_wt_val,          // [13] N_full_block_wt
        chunk_width_in_tiles_val,        // [14] chunk_width_in_tiles
        chunks_per_mm_N_full_block_val,  // [15] chunks_per_mm_N_full_block
        // [16+] fabric_mux CT args appended after (num_ct_args = 21 in writer kernel)
    };

    append_fabric_mux_connection_ct_args(
        tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
        mux_kernel_config,
        num_workers_per_direction,
        sender_writer_compile_args);

    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), unicast_forward_args.begin(), unicast_forward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), mcast_forward_args.begin(), mcast_forward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), unicast_backward_args.begin(), unicast_backward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), mcast_backward_args.begin(), mcast_backward_args.end());

    if (intermediate_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(intermediate_tensor, sender_writer_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(intermediate_tensor.mesh_tensor()).append_to(sender_writer_compile_args);
    }
    if (output_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(output_tensor, sender_writer_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(sender_writer_compile_args);
    }

    std::string sender_writer_kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/ccl/strided_reduce_scatter_async/"
        "device/kernels/minimal_ring_strided_reduce_scatter_async_writer.cpp";

    const auto writer_kernel_id = static_cast<KernelHandle>(program.kernels.size());
    program.kernels.push_back(KernelDescriptor{
        .kernel_source = sender_writer_kernel_path,
        .core_ranges = sender_worker_core_range_set,
        .compile_time_args = std::move(sender_writer_compile_args),
        .defines = kernel_defines(writer_compute_defines),
        .config = WriterConfigDescriptor{},
    });

    using WriterCrta = ttnn::experimental::ccl::strided_reduce_scatter_common_args::Writer;
    static_assert(
        WriterCrta::slice_Ht == 0 && WriterCrta::intermediate == 1 && WriterCrta::output == 2 &&
        WriterCrta::semaphore_0 == 3 && WriterCrta::semaphore_1 == 4 && WriterCrta::batch_ready == 5 &&
        WriterCrta::barrier == 6 && WriterCrta::my_chip_id == 7 && WriterCrta::count == 8);
    KernelDescriptor::RTArgList writer_common_args;
    writer_common_args.reserve(WriterCrta::count);
    writer_common_args.push_back(slice_Ht);  // smuggled-rta-ok: runtime row count, re-applied on cache hit
    writer_common_args.push_back(intermediate_tensor.mesh_tensor());
    writer_common_args.push_back(output_tensor.mesh_tensor());
    writer_common_args.push_back(static_cast<uint32_t>(
        semaphore.at(0).address()));  // smuggled-rta-ok: caller semaphore is outside the program hash and
                                      // re-applied on cache hit
    writer_common_args.push_back(static_cast<uint32_t>(
        semaphore.at(1).address()));  // smuggled-rta-ok: caller semaphore is outside the program hash and
                                      // re-applied on cache hit
    writer_common_args.push_back(static_cast<uint32_t>(
        semaphore.at(num_directions_per_link).address()));  // smuggled-rta-ok: caller semaphore is outside
                                                            // the program hash and re-applied on cache hit
    writer_common_args.push_back(
        barrier_semaphore.has_value()
            ? static_cast<uint32_t>(
                  barrier_semaphore.value().address())  // smuggled-rta-ok: caller semaphore is outside the
                                                        // program hash and re-applied on cache hit
            : 0);
    writer_common_args.push_back(ring_index);
    program.kernels[writer_kernel_id].emplace_common_runtime_args(writer_common_args);

    // Reduce kernel
    auto sender_reduce_kernel_config = tt::tt_metal::ComputeConfig{};
    sender_reduce_kernel_config.compile_args = {
        input_cb_index,                  // [0]  input_cb_id
        intermediate_cb_index,           // [1]  intermediate_cb
        compute_output_cb_index,         // [2]  output_cb
        tile_granularity,                // [3]  tile_granularity
        ring_size,                       // [4]  ring_size
        input_tensor_B,                  // [5]  input_tensor_B
        mm_block_ht_val,                 // [6]  mm_block_ht
        mm_cores_y_val,                  // [7]  mm_cores_y
        chunk_width_in_tiles_val,        // [8]  chunk_width_in_tiles
        chunks_per_mm_N_full_block_val,  // [9]  chunks_per_mm_N_full_block
        slice_Wt,                        // [10] slice_Wt
        mm_N_full_block_wt_val,          // [11] mm_N_full_block_wt
    };
    // Append addcmul CB indices for the compute kernel.
    if (fuse_rs_addcmul) {
        sender_reduce_kernel_config.compile_args.push_back(addcmul_temp_cb_index);  // [12]
        sender_reduce_kernel_config.compile_args.push_back(addcmul_a_cb_index);     // [13]
        sender_reduce_kernel_config.compile_args.push_back(addcmul_b_cb_index);     // [14]
    }
    sender_reduce_kernel_config.defines = reduce_compute_defines;

    std::string sender_reduce_kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/ccl/strided_reduce_scatter_async/"
        "device/kernels/minimal_ring_reduction.cpp";

    const auto sender_reduce_kernel_id = static_cast<KernelHandle>(program.kernels.size());
    program.kernels.push_back(KernelDescriptor{
        .kernel_source = sender_reduce_kernel_path,
        .core_ranges = sender_worker_core_range_set,
        .compile_time_args = std::move(sender_reduce_kernel_config.compile_args),
        .defines = kernel_defines(sender_reduce_kernel_config.defines),
        .config = ComputeConfigDescriptor{},
    });

    using ReduceCrta = ttnn::experimental::ccl::strided_reduce_scatter_common_args::Reduce;
    static_assert(
        ReduceCrta::slice_Ht == 0 && ReduceCrta::addcmul_scalar == 1 && ReduceCrta::my_chip_id == 2 &&
        ReduceCrta::count == 3);
    program.kernels[sender_reduce_kernel_id].emplace_common_runtime_args(
        {slice_Ht,
         addcmul_scalar_bits(fused_ternary_scalar),
         ring_index});  // smuggled-rta-ok: row count, scalar (override), ring rank (per device, fixed)

    auto worker_core_iter = sender_worker_core_range_set.ranges().cbegin();
    auto mux_core_iter = mux_core_range_set.ranges().cbegin();
    auto termination_master_core_iter = termination_master_core_ranges.cbegin();
    // A 2-device pair splits the forwarding links between the two directions (ring_pair_mux_link).
    std::vector<uint32_t> pair_links;
    if (pair_shared_neighbour) {
        pair_links = tt::tt_fabric::get_forwarding_link_indices(
            *mesh_device,
            mesh_device->get_fabric_node_id(sender_device_coord),
            mesh_device->get_fabric_node_id(forward_coord.value()));
    }
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            CoreCoord mux_virtual_core = {0, 0};
            if (mux_connection_valid(dir)) {
                auto mux_logical_core = *((mux_core_iter++)->begin());
                mux_virtual_core = mesh_device->worker_core_from_logical_core(mux_logical_core);

                std::vector<uint32_t> mux_rt_args = {};
                const auto src_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                if (dir) {  // forward
                    const auto dst_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                    mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args(
                        *mesh_device,
                        src_node_id,
                        dst_node_id,
                        pair_shared_neighbour ? ring_pair_mux_link(pair_links, link, true, num_links) : link,
                        program,
                        {mux_logical_core});
                } else {
                    const auto dst_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                    mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args(
                        *mesh_device,
                        src_node_id,
                        dst_node_id,
                        pair_shared_neighbour ? ring_pair_mux_link(pair_links, link, false, num_links) : link,
                        program,
                        {mux_logical_core});
                }
                KernelDescriptor::RTArgList mux_args;
                mux_args.append(mux_rt_args);
                program.kernels[mux_kernel_id].emplace_runtime_args(mux_logical_core, mux_args);
            }

            auto termination_master_logical_core = *((termination_master_core_iter++)->begin());
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                auto core = *((worker_core_iter++)->begin());
                CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

                uint32_t worker_id = (link * num_workers_per_direction) + worker;
                uint32_t num_workers = num_links * num_workers_per_direction;

                KernelDescriptor::RTArgList reader_rt_args;
                reader_rt_args.push_back(dir);
                reader_rt_args.push_back(worker_id);
                reader_rt_args.push_back(num_workers);
                // Input uses TensorAccessorArgs (see above) — no shard-map RT args, just the address.
                if (intermediate_is_sharded) {
                    std::vector<uint32_t> shard_args;
                    shard_builder::extend_sharding_run_time_args(intermediate_tensor, shard_args);
                    reader_rt_args.append(shard_args);
                }
                if (fuse_op) {
                    std::vector<uint32_t> fused_args;
                    fused_op_signaler->push_reduce_scatter_fused_op_rt_args(fused_args);
                    reader_rt_args.append(fused_args);
                }
                if (fuse_mm_op) {
                    reader_rt_args.push_back(mm_fused_op_signaler->mm_progress_counters_buffer);
                }
                if (mm_window_blocks.has_value()) {
                    // This reader's slot must match the kernel's effective_worker_id
                    // (worker_id + direction * num_workers), which is how tiles are striped.
                    reader_rt_args.push_back(mm_fused_op_signaler->rs_credit_counters_buffer);
                    reader_rt_args.push_back(num_mm_cores);
                    for (const auto& c : mm_cores_noc) {
                        reader_rt_args.push_back(static_cast<uint32_t>(c.x));
                        reader_rt_args.push_back(static_cast<uint32_t>(c.y));
                    }
                }
                program.kernels[reader_kernel_id].emplace_runtime_args(core, reader_rt_args);

                CoreCoord termination_master_virtual_core =
                    mesh_device->worker_core_from_logical_core(termination_master_logical_core);

                // Writer RT args
                const uint32_t use_barrier_sem = barrier_semaphore.has_value() && !using_persistent_buffers;
                KernelDescriptor::RTArgList writer_rt_args;
                writer_rt_args.push_back(static_cast<uint32_t>(virtual_core.x));  // out_ready_sem_noc0_x
                writer_rt_args.push_back(static_cast<uint32_t>(virtual_core.y));  // out_ready_sem_noc0_y
                writer_rt_args.push_back(use_barrier_sem);
                writer_rt_args.push_back(dir);
                writer_rt_args.push_back(worker_id);
                writer_rt_args.push_back(num_workers);
                append_fabric_mux_connection_rt_args(
                    mux_connection_valid(dir),
                    mux_virtual_core,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_kernel_config,
                    core,
                    worker,
                    worker == 0,
                    termination_master_virtual_core,
                    program,
                    writer_rt_args);
                if (intermediate_is_sharded) {
                    std::vector<uint32_t> shard_args;
                    shard_builder::extend_sharding_run_time_args(intermediate_tensor, shard_args);
                    writer_rt_args.append(shard_args);
                }
                if (output_is_sharded) {
                    std::vector<uint32_t> shard_args;
                    shard_builder::extend_sharding_run_time_args(output_tensor, shard_args);
                    writer_rt_args.append(shard_args);
                }
                program.kernels[writer_kernel_id].emplace_runtime_args(core, writer_rt_args);

                KernelDescriptor::RTArgList reduce_rt_args;
                reduce_rt_args.push_back(dir);
                reduce_rt_args.push_back(worker_id);
                reduce_rt_args.push_back(num_workers);
                program.kernels[sender_reduce_kernel_id].emplace_runtime_args(core, reduce_rt_args);
            }
        }
    }

    return {
        reader_kernel_id,
        writer_kernel_id,
        sender_reduce_kernel_id,
        mm_progress_counters_buffer,
        captured_mm_progress_counters_addr,
        rs_credit_counters_buffer,
        captured_rs_credit_counters_addr};
}

void ring_strided_reduce_scatter_async_helper_override_runtime_arguments(
    tt::tt_metal::Program& program,
    const StridedReduceScatterProgramArtifacts& artifacts,
    const std::optional<tt::tt_metal::GlobalSemaphore>& barrier_semaphore,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphore,
    uint32_t slice_Ht,
    const Tensor& input,
    const Tensor& intermed,
    const Tensor& output,
    std::optional<float> fused_ternary_scalar,
    const std::optional<const Tensor>& addcmul_a,
    const std::optional<const Tensor>& addcmul_b) {
    using ReaderCrta = ttnn::experimental::ccl::strided_reduce_scatter_common_args::Reader;
    using WriterCrta = ttnn::experimental::ccl::strided_reduce_scatter_common_args::Writer;
    using ReduceCrta = ttnn::experimental::ccl::strided_reduce_scatter_common_args::Reduce;

    auto& reader_args = GetCommonRuntimeArgs(program, artifacts.reader_kernel_id);
    reader_args[ReaderCrta::slice_Ht] = slice_Ht;
    reader_args[ReaderCrta::input] = input.mesh_buffer().address();
    reader_args[ReaderCrta::intermediate] = intermed.mesh_buffer().address();
    reader_args[ReaderCrta::semaphore_0] = semaphore.at(0).address();
    reader_args[ReaderCrta::semaphore_1] = semaphore.at(1).address();
    if (addcmul_a.has_value() && addcmul_b.has_value()) {
        reader_args[ReaderCrta::addcmul_a] = addcmul_a->mesh_buffer().address();
        reader_args[ReaderCrta::addcmul_b] = addcmul_b->mesh_buffer().address();
    }

    auto& writer_args = GetCommonRuntimeArgs(program, artifacts.writer_kernel_id);
    writer_args[WriterCrta::slice_Ht] = slice_Ht;
    writer_args[WriterCrta::intermediate] = intermed.mesh_buffer().address();
    writer_args[WriterCrta::output] = output.mesh_buffer().address();
    writer_args[WriterCrta::semaphore_0] = semaphore.at(0).address();
    writer_args[WriterCrta::semaphore_1] = semaphore.at(1).address();
    writer_args[WriterCrta::batch_ready] = semaphore.at(2).address();
    if (barrier_semaphore.has_value()) {
        writer_args[WriterCrta::barrier] = barrier_semaphore->address();
    }

    auto& reduce_args = GetCommonRuntimeArgs(program, artifacts.reduce_kernel_id);
    reduce_args[ReduceCrta::slice_Ht] = slice_Ht;
    reduce_args[ReduceCrta::addcmul_scalar] = addcmul_scalar_bits(fused_ternary_scalar);
}

}  // namespace ttnn

// Implementations for the TMP namespace - wrappers to ttnn namespace functions
namespace ttnn::operations::experimental::ccl::strided_reduce_scatter_async::detail {

// Mesh Workload Factory implementations
RingStridedReduceScatterMeshWorkloadFactory::cached_mesh_workload_t
RingStridedReduceScatterMeshWorkloadFactory::create_mesh_workload(
    const operation_attributes_t& operation_attributes,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    tt::tt_metal::distributed::MeshWorkload mesh_workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;

    for (const auto& coord : tensor_coords.coords()) {
        auto cached_program = create_at(operation_attributes, coord, tensor_args, tensor_return_value);
        mesh_workload.add_program(ttnn::MeshCoordinateRange(coord), std::move(cached_program.program));
        shared_variables.emplace(ttnn::MeshCoordinateRange(coord), std::move(cached_program.shared_variables));
    }

    return {std::move(mesh_workload), std::move(shared_variables)};
}

ttnn::device_operation::CachedProgram<RingStridedReduceScatterMeshWorkloadFactory::shared_variables_t>
RingStridedReduceScatterMeshWorkloadFactory::create_at(
    const operation_attributes_t& operation_attributes,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input_tensor = tensor_args.input_tensor;
    auto& intermediate_tensor = tensor_return_value.at(0);
    auto& output_tensor = tensor_return_value.at(1);

    const auto forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, mesh_coordinate, 1, operation_attributes.topology, operation_attributes.cluster_axis);
    const auto backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, mesh_coordinate, -1, operation_attributes.topology, operation_attributes.cluster_axis);
    TT_FATAL(forward_coord.has_value() || backward_coord.has_value(), "forward_coord or backward_coord is null");

    const uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, mesh_coordinate, operation_attributes.cluster_axis);

    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> fused_op_signaler = std::nullopt;
    std::optional<ttnn::experimental::ccl::StridedReduceScatterFusedOpSignaler> mm_fused_op_signaler = std::nullopt;
    tt::tt_metal::ProgramDescriptor program_descriptor;
    auto shared_vars = ::ttnn::build_ring_strided_reduce_scatter_async_program_artifacts(
        program_descriptor,
        input_tensor,
        intermediate_tensor,
        mesh_coordinate,
        forward_coord,
        backward_coord,
        output_tensor,
        operation_attributes.dim,
        operation_attributes.num_links,
        operation_attributes.ring_size,
        ring_index,
        operation_attributes.topology,
        operation_attributes.semaphore,
        operation_attributes.barrier_semaphore,
        operation_attributes.using_persistent_buffers,
        operation_attributes.sub_device_id,
        fused_op_signaler,
        mm_fused_op_signaler,
        operation_attributes.num_workers_per_link,
        operation_attributes.num_buffers_per_channel,
        CoreCoord(0, 0),
        operation_attributes.mm_cores_y,
        operation_attributes.mm_block_ht,
        operation_attributes.mm_block_wt,
        operation_attributes.mm_N_full_block_wt,
        operation_attributes.chunk_width_in_mm_blocks,
        std::nullopt,  // mm_window_blocks: standalone RS reads a full matmul output, never a window
        std::nullopt,  // mm_logical_Ht
        std::nullopt,  // mm_credit_counters
        std::nullopt,  // fused_ternary_scalar
        std::nullopt,  // addcmul_input_tensor1
        std::nullopt,  // addcmul_input_tensor2
        std::nullopt);  // mm_progress_counters (fused MM->RS only)

    tt::tt_metal::Program program{*input_tensor.device(), program_descriptor};
    return {std::move(program), std::move(shared_vars)};
}

void RingStridedReduceScatterMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input = tensor_args.input_tensor;
    const auto& intermediate = tensor_return_value.at(0);
    const auto& output = tensor_return_value.at(1);

    const uint32_t slice_Ht = input.padded_shape()[-2] / tt::constants::TILE_HEIGHT;
    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        const auto& shared_vars = cached_workload.shared_variables.at(coordinate_range);

        ::ttnn::ring_strided_reduce_scatter_async_helper_override_runtime_arguments(
            program,
            shared_vars,
            operation_attributes.barrier_semaphore,
            operation_attributes.semaphore,
            slice_Ht,
            input,
            intermediate,
            output,
            std::nullopt,   // fused_ternary_scalar
            std::nullopt,   // addcmul_a
            std::nullopt);  // addcmul_b
    }
}

}  // namespace ttnn::operations::experimental::ccl::strided_reduce_scatter_async::detail
