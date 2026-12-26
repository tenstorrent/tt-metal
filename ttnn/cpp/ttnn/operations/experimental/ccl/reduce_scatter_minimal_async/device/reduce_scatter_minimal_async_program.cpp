// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include <algorithm>
#include <array>
#include <type_traits>
#include <sstream>
#include <ranges>
#include <optional>

#include <tt-metalium/mesh/allocator.hpp>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

#include "ttnn/operations/experimental/ccl/composite_common.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_minimal_async_op_device_operation_types.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_ring_program_factory.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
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

using namespace tt::constants;
using namespace tt::tt_metal;

// Import types from the new pattern
using ttnn::experimental::prim::ReduceScatterDescriptorArtifacts;

namespace ttnn {

namespace operations::experimental::ccl::detail {

std::unordered_map<std::string, uint32_t> get_ring_reader_named_compile_args(
    const uint32_t ring_index,
    const uint32_t ring_size,
    const uint32_t input_cb_index,
    const uint32_t intermediate_cb_index,
    const uint32_t intermediate_2_cb_index,
    const uint32_t reader_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t page_size,
    const uint32_t input_batch_num_pages,
    const uint32_t output_batch_num_pages,
    const uint32_t input_channel_num_pages,
    const uint32_t output_channel_num_pages,
    const uint32_t input_tensor_B,
    const uint32_t input_tensor_Wt,
    const uint32_t slice_C,
    const uint32_t slice_Ht,
    const uint32_t slice_Wt,
    const bool fuse_op,
    const uint32_t normalized_dim) {
    return {
        {"my_chip_id", ring_index},
        {"ring_size", ring_size},
        {"cb_input_id", input_cb_index},
        {"cb_interm_id", intermediate_cb_index},
        {"cb_interm2_id", intermediate_2_cb_index},
        {"cb_reader_output_id", reader_output_cb_index},
        {"tile_granularity", tile_granularity},
        {"page_size", page_size},
        {"input_batch_num_pages", input_batch_num_pages},
        {"output_batch_num_pages", output_batch_num_pages},
        {"input_channel_num_pages", input_channel_num_pages},
        {"output_channel_num_pages", output_channel_num_pages},
        {"input_tensor_B", input_tensor_B},
        {"input_tensor_Wt", input_tensor_Wt},
        {"slice_C", slice_C},
        {"slice_Ht", slice_Ht},
        {"slice_Wt", slice_Wt},
        {"fuse_op", fuse_op},
        {"dim", normalized_dim},
    };
}

std::unordered_map<std::string, uint32_t> get_ring_writer_named_compile_args(
    const uint32_t ring_index,
    const uint32_t ring_size,
    const uint32_t compute_output_cb_index,
    const uint32_t reader_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t page_size,
    const uint32_t num_tiles_to_write_per_packet,
    const uint32_t output_batch_num_pages,
    const uint32_t input_batch_num_pages,
    const uint32_t input_channel_num_pages,
    const uint32_t output_channel_num_pages,
    const uint32_t input_tensor_B,
    const uint32_t input_tensor_Wt,
    const uint32_t slice_C,
    const uint32_t slice_Ht,
    const uint32_t slice_Wt,
    const uint32_t normalized_dim,
    const bool fuse_op) {
    return {
        {"my_chip_id", ring_index},
        {"ring_size", ring_size},
        {"cb_compute_output_id", compute_output_cb_index},
        {"cb_reader_output_id", reader_output_cb_index},
        {"tile_granularity", tile_granularity},
        {"page_size", page_size},
        {"num_tiles_to_write_per_packet", num_tiles_to_write_per_packet},
        {"output_batch_num_pages", output_batch_num_pages},
        // Batch stride of the tiled (input-shaped) intermediate; the writer needs it to give each
        // batch its own staging region on that layout, as the chunk-paged one already does.
        {"input_batch_num_pages", input_batch_num_pages},
        {"input_channel_num_pages", input_channel_num_pages},
        {"output_channel_num_pages", output_channel_num_pages},
        {"input_tensor_B", input_tensor_B},
        {"input_tensor_Wt", input_tensor_Wt},
        {"slice_C", slice_C},
        {"slice_Ht", slice_Ht},
        {"slice_Wt", slice_Wt},
        {"dim", normalized_dim},
        {"fuse_op", fuse_op},
    };
}

std::unordered_map<std::string, uint32_t> get_ring_compute_named_compile_args(
    const uint32_t input_cb_index,
    const uint32_t intermediate_cb_index,
    const uint32_t intermediate_2_cb_index,
    const uint32_t compute_output_cb_index,
    const uint32_t tile_granularity,
    const uint32_t ring_size,
    const uint32_t input_tensor_B,
    const uint32_t slice_C,
    const bool fuse_op) {
    return {
        {"cb_input_id", input_cb_index},
        {"cb_interm_id", intermediate_cb_index},
        {"cb_interm2_id", intermediate_2_cb_index},
        {"cb_compute_output_id", compute_output_cb_index},
        {"tile_granularity", tile_granularity},
        {"ring_size", ring_size},
        {"input_tensor_B", input_tensor_B},
        {"slice_C", slice_C},
        {"fuse_op", fuse_op},
    };
}

}  // namespace operations::experimental::ccl::detail

using namespace ccl;

namespace {

tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs sorted_named_args(
    const std::unordered_map<std::string, uint32_t>& named_args) {
    // Sorted so the descriptor (and with it the program hash) does not depend on unordered_map iteration order.
    tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs sorted(named_args.begin(), named_args.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

// Values of the ReduceScatterCommonArgs::barrier..ack slots.
std::array<uint32_t, 4> reduce_scatter_semaphore_args(
    const std::optional<GlobalSemaphore>& barrier_semaphore, const std::vector<GlobalSemaphore>& semaphore) {
    using Args = ttnn::ccl::ReduceScatterCommonArgs;
    static_assert(
        Args::semaphore_0 == Args::barrier + 1 && Args::semaphore_1 == Args::barrier + 2 &&
        Args::ack == Args::barrier + 3 && Args::count == Args::barrier + 4);
    return {
        barrier_semaphore.has_value() ? static_cast<uint32_t>(barrier_semaphore->address()) : 0u,
        static_cast<uint32_t>(semaphore.at(0).address()),
        static_cast<uint32_t>(semaphore.at(1).address()),
        static_cast<uint32_t>(semaphore.at(2).address()),
    };
}

// Common runtime args of the reduce-scatter kernels, in ReduceScatterCommonArgs order: input, intermediate, output,
// penult (0 when absent), then the semaphore slots.
void append_reduce_scatter_common_args(
    tt::tt_metal::KernelDescriptor::RTArgList& common_args,
    const std::optional<GlobalSemaphore>& barrier,
    const std::vector<GlobalSemaphore>& semaphores,
    const Tensor& input,
    const Tensor& intermediate,
    const Tensor& output,
    const std::optional<Tensor>& penult) {
    TT_FATAL(input.is_allocated(), "reduce_scatter input buffer is null");
    TT_FATAL(intermediate.is_allocated(), "reduce_scatter intermediate buffer is null");
    TT_FATAL(output.is_allocated(), "reduce_scatter output buffer is null");
    common_args.push_back(input.buffer());
    common_args.push_back(intermediate.buffer());
    common_args.push_back(output.buffer());
    if (penult.has_value()) {
        TT_FATAL(penult->is_allocated(), "reduce_scatter penult intermediate buffer is null");
        common_args.push_back(penult->buffer());
    } else {
        common_args.push_back(0u);
    }
    for (const uint32_t semaphore_arg : reduce_scatter_semaphore_args(barrier, semaphores)) {
        // Semaphore addresses are not tensor addresses, so they cannot be bindings.
        common_args.push_back(
            semaphore_arg);  // smuggled-rta-ok: GlobalSemaphore address, workload-scoped or re-applied
    }
}

}  // namespace

ReduceScatterDescriptorArtifacts build_ring_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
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
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    auto* mesh_device = input_tensor.device();
    [[maybe_unused]] bool is_first_chip = ring_index == 0;
    [[maybe_unused]] bool is_last_chip = ring_index == ring_size - 1;

    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    TT_FATAL(ring_size % 2 == 0, "reduce_scatter_minimal_async ring implementation doesn't support odd ring size");

    bool fuse_op = fused_op_signaler.has_value();
    // Fused with a batched producer, the ring kernels make one traversal per batch so each batch's
    // reduce-scatter overlaps the matmul producing the next; every worker then has to hold a share of
    // every batch, which the page-major split gives and the unit-major split does not.

    // op hyperparams
    // Get worker cores
    // 2 senders per direction (2: forward, backward) per link (num_links)
    // Each sender is reader + compute + writer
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
    if (num_workers_per_direction == 1) {
        num_mux_cores_per_direction_per_link = 0;
    }
    uint32_t num_buffers_full_size_channels = num_buffers_per_channel.value_or(1);
    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);

    uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);

    // Get OP Config, topology config
    uint32_t page_size = input_tensor.mesh_buffer().page_size();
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
    if (num_mux_cores_per_direction_per_link) {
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
                }
            }
        }
    } else {
        uint32_t core_id = 0;
        for (uint32_t link = 0; link < num_links; link++) {
            for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
                for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                    const auto& worker_core = all_cores[core_id++];
                    sender_worker_core_ranges.emplace_back(worker_core);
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
    const uint32_t input_tensor_Ht = input_tensor_shape[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t input_tensor_Wt = input_tensor_shape[-1] / tt::constants::TILE_WIDTH;

    uint32_t slice_C = input_tensor_C;
    uint32_t slice_Ht = input_tensor_Ht;
    uint32_t slice_Wt = input_tensor_Wt;
    if (normalized_dim == 1) {
        slice_C /= ring_size;
    } else if (normalized_dim == 2) {
        slice_Ht /= ring_size;
    } else if (normalized_dim == 3) {
        slice_Wt /= ring_size;
    } else {
        TT_FATAL(false, "the fused reduce_scatter ring implementation only supports scattering on dim 1, 2, or 3");
    }

    const uint32_t input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    const uint32_t output_tensor_num_pages = input_tensor_num_pages / ring_size;
    const uint32_t input_batch_num_pages = input_tensor_num_pages / input_tensor_B;
    const bool per_batch_traversals = fuse_op && input_tensor_B > 1;
    const uint32_t output_batch_num_pages = output_tensor_num_pages / input_tensor_B;
    const uint32_t input_channel_num_pages = input_batch_num_pages / input_tensor_C;
    const uint32_t output_channel_num_pages = output_batch_num_pages / slice_C;

    // Extract compute kernel config parameters
    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(compute_kernel_config);
    const tt::tt_metal::MathFidelity math_fidelity = compute_kernel_config.has_value()
                                                         ? ttnn::get_math_fidelity(compute_kernel_config)
                                                         : tt::tt_metal::MathFidelity::HiFi4;
    // Hardware constraint: FP32 destination accumulator can only hold 4 tiles vs 8 for FP16
    const uint32_t max_dst_size = fp32_dest_acc_en ? 4 : 8;

    // scatter-write currently only supports 4 distinct noc addresses
    uint32_t max_target_noc_addresses_per_packet = 4;

    // L1 Scratch CB Creation
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    uint32_t l1_scratch_cb_page_size_bytes = page_size;
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_cb_page_size_bytes;
    uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);
    uint32_t tile_granularity = std::min(4 * num_tiles_to_write_per_packet, max_dst_size);
    uint32_t cb_num_pages = 2 * tile_granularity;  // double buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    // Contiguous fast path: when enabled, the intermediate is a chunk-paged row-major staging tensor
    // and the writer sends whole chunks with fused-unicast writes instead of scatter. The sizing must
    // match compute_output_specs exactly, so both derive it from the same helper. Which layout applies
    // is read off the intermediate tensor actually in use (either caller-provided or the one
    // compute_output_specs sized), so this cannot disagree with what was allocated. See
    // rs-contiguous-interm-design.
    const auto staging = ttnn::experimental::ccl::reduce_scatter_ring_interm_staging_params(
        input_tensor, topology, dim, ring_size, fp32_dest_acc_en);
    const bool use_contiguous_interm = ttnn::experimental::ccl::reduce_scatter_use_contiguous_interm(
        input_tensor, intermediate_tensor, topology, dim, ring_size, fp32_dest_acc_en);
    if (use_contiguous_interm) {
        TT_FATAL(
            staging.tile_granularity == tile_granularity,
            "contiguous-interm tile_granularity mismatch: {} vs {}",
            staging.tile_granularity,
            tile_granularity);
        const uint32_t dram_alignment =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).dram_alignment();
        TT_FATAL(
            staging.page_bytes % dram_alignment == 0,
            "contiguous-interm page bytes ({}) must be a multiple of DRAM alignment ({}); otherwise the "
            "device page stride (aligned_page_size) would not match chunk_id*page_bytes addressing",
            staging.page_bytes,
            dram_alignment);
    } else if (input_tensor_B > 1) {
        // The tiled staging layout gives every batch its own region at b * input_batch_num_pages, and all
        // batches are in flight within one ring step, so the intermediate has to hold the whole input. The
        // shared-region layout this replaced only needed one batch's worth, and a caller-provided buffer
        // sized that way (the fused matmul + reduce-scatter test did this) is otherwise overrun silently
        // into whatever follows it in DRAM. The public op already rejects such a buffer in validate; this
        // covers callers that reach the builder directly, such as matmul_reduce_scatter_async.
        TT_FATAL(
            intermediate_tensor.mesh_buffer().num_pages() >= input_tensor_num_pages,
            "reduce_scatter_minimal_async: the tiled intermediate must hold the whole input ({} pages) so that "
            "each of the {} batches can stage into its own region; got {} pages. Allocate it with the input "
            "tensor's shape.",
            input_tensor_num_pages,
            input_tensor_B,
            intermediate_tensor.mesh_buffer().num_pages());
    }

    // input_tensor from reader -> compute
    uint32_t input_cb_index = tt::CB::c_in0;
    // interm_tensor from reader -> compute
    uint32_t intermediate_cb_index = tt::CB::c_in1;
    // output_tensor from reader -> compute
    uint32_t intermediate_2_cb_index = tt::CB::c_in2;
    // input_tensor from reader -> writer
    uint32_t reader_output_cb_index = tt::CB::c_in3;
    // reduced tensor from compute -> writer
    uint32_t compute_output_cb_index = tt::CB::c_in4;
    for (const uint32_t cb_index :
         {input_cb_index,
          intermediate_cb_index,
          intermediate_2_cb_index,
          reader_output_cb_index,
          compute_output_cb_index}) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = cb_num_pages * l1_scratch_cb_page_size_bytes,
            .core_ranges = sender_worker_core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_index),
                .data_format = df,
                .page_size = l1_scratch_cb_page_size_bytes,
            }}},
        });
    }

    std::map<std::string, std::string> writer_defines;
    if (num_mux_cores_per_direction_per_link) {
        writer_defines["USE_WORKER_MUX"] = "1";
    }

    // KERNEL CREATION
    if (fuse_op) {
        fused_op_signaler->init_reduce_scatter(desc, mesh_device, sender_worker_core_range_set);
    }

    // Kernel Runtime Args
    const auto buffer_size_bytes_full_size_channel =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    // Transient Fabric Mux V2: one mux core per (link, direction), serving num_workers_per_direction
    // client channels (one channel per sender worker). The V2 mux auto-terminates once all of its
    // clients close their connections, so no explicit termination signalling is required. The mux
    // kernels themselves are created per-core in the loop below via add_fabric_mux_v2_to_program (each
    // needs the src/dst fabric node ids + link for the direction it forwards to).
    // The mux's map goes in program-local L1 (a circular buffer on the mux cores), so it stays clear of persistent
    // L1 there, and the program's L1 validation keeps it below L1 buffers such as carried semaphores (#56769).
    tt::tt_fabric::FabricMuxV2Config mux_config(
        *mesh_device,
        static_cast<uint8_t>(num_workers_per_direction),
        static_cast<uint8_t>(num_buffers_full_size_channels),
        buffer_size_bytes_full_size_channel,
        /*base_l1_address=*/0);
    if (!mux_core_range_set.empty()) {
        mux_config.place_in_program_local_l1(desc, mux_core_range_set);
    }

    auto reader_named_compile_args = operations::experimental::ccl::detail::get_ring_reader_named_compile_args(
        ring_index,
        ring_size,
        input_cb_index,
        intermediate_cb_index,
        intermediate_2_cb_index,
        reader_output_cb_index,
        tile_granularity,
        page_size,
        input_batch_num_pages,
        output_batch_num_pages,
        input_channel_num_pages,
        output_channel_num_pages,
        input_tensor_B,
        input_tensor_Wt,
        slice_C,
        slice_Ht,
        slice_Wt,
        fuse_op,
        normalized_dim);
    // Staging-layout switch consumed by the unified ring reader. chunks_per_channel is only read
    // by the chunk-paged branch, but the named arg must always be present for the kernel to
    // compile, so it is passed unconditionally.
    reader_named_compile_args["contiguous_interm"] = use_contiguous_interm ? 1 : 0;
    reader_named_compile_args["chunks_per_channel"] = staging.chunks_per_channel;

    // Positional args: TensorAccessorArgs
    std::vector<uint32_t> reader_compile_args;
    tt::tt_metal::TensorAccessorArgs(input_tensor.mesh_tensor()).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(intermediate_tensor.mesh_tensor()).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(reader_compile_args);
    TT_FATAL(
        !use_contiguous_interm || penult_intermediate_tensor.has_value(),
        "contiguous-interm path requires a penult intermediate staging tensor");
    // Penult intermediate staging accessor. Only the chunk-paged branch reads it; the tiled branch gets the
    // output tensor's args as a placeholder (paired with a null address below) so that both
    // branches share one compile-time/runtime arg layout.
    const auto& penult_intermediate_accessor_source =
        use_contiguous_interm ? *penult_intermediate_tensor : output_tensor;
    tt::tt_metal::TensorAccessorArgs(penult_intermediate_accessor_source.mesh_tensor()).append_to(reader_compile_args);

    const std::string reader_kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/kernels/"
        "ring_reduce_scatter_minimal_async_reader.cpp";

    const size_t reader_kernel_index = desc.kernels.size();
    {
        tt::tt_metal::KernelDescriptor reader;
        reader.kernel_source = reader_kernel_path;
        reader.core_ranges = sender_worker_core_range_set;
        reader.compile_time_args = reader_compile_args;
        reader.named_compile_time_args = sorted_named_args(reader_named_compile_args);
        reader.config = tt::tt_metal::ReaderConfigDescriptor{};
        desc.kernels.push_back(std::move(reader));
    }

    // Writer
    auto writer_named_compile_args = operations::experimental::ccl::detail::get_ring_writer_named_compile_args(
        ring_index,
        ring_size,
        compute_output_cb_index,
        reader_output_cb_index,
        tile_granularity,
        page_size,
        num_tiles_to_write_per_packet,
        output_batch_num_pages,
        input_batch_num_pages,
        input_channel_num_pages,
        output_channel_num_pages,
        input_tensor_B,
        input_tensor_Wt,
        slice_C,
        slice_Ht,
        slice_Wt,
        normalized_dim,
        fuse_op);
    // Staging-layout switch consumed by the unified ring writer. The chunk-paged sizing args are
    // only read by that branch, but must always be present for the kernel to compile.
    writer_named_compile_args["contiguous_interm"] = use_contiguous_interm ? 1 : 0;
    writer_named_compile_args["chunks_per_channel"] = staging.chunks_per_channel;
    writer_named_compile_args["interm_tiles_per_packet"] = staging.interm_tiles_per_packet;

    // Positional args: routing info, TensorAccessorArgs. The V2 fabric mux client needs no worker-side
    // compile-time args (the device-side FabricMuxV2Sender is built entirely from runtime args).
    std::vector<uint32_t> writer_compile_args;
    // Each TensorAccessorArgs always emits args_config and aligned_page_size; a sharded accessor reserves the
    // extra space for its own shape/bank words when appending.
    constexpr uint32_t min_args_per_tensor_accessor = 2;
    writer_compile_args.reserve(
        unicast_forward_args.size() + mcast_forward_args.size() + unicast_backward_args.size() +
        mcast_backward_args.size() + 2 * min_args_per_tensor_accessor);

    writer_compile_args.insert(writer_compile_args.end(), unicast_forward_args.begin(), unicast_forward_args.end());
    writer_compile_args.insert(writer_compile_args.end(), mcast_forward_args.begin(), mcast_forward_args.end());
    writer_compile_args.insert(writer_compile_args.end(), unicast_backward_args.begin(), unicast_backward_args.end());
    writer_compile_args.insert(writer_compile_args.end(), mcast_backward_args.begin(), mcast_backward_args.end());
    tt::tt_metal::TensorAccessorArgs(intermediate_tensor.mesh_tensor()).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(writer_compile_args);
    // See the reader above: placeholder accessor args keep one arg layout for both branches.
    tt::tt_metal::TensorAccessorArgs(penult_intermediate_accessor_source.mesh_tensor()).append_to(writer_compile_args);

    const std::string writer_kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/kernels/"
        "ring_reduce_scatter_minimal_async_writer.cpp";

    const size_t writer_kernel_index = desc.kernels.size();
    {
        tt::tt_metal::KernelDescriptor writer;
        writer.kernel_source = writer_kernel_path;
        writer.core_ranges = sender_worker_core_range_set;
        writer.compile_time_args = writer_compile_args;
        writer.named_compile_time_args = sorted_named_args(writer_named_compile_args);
        writer.defines = {writer_defines.begin(), writer_defines.end()};
        writer.config = tt::tt_metal::WriterConfigDescriptor{};
        desc.kernels.push_back(std::move(writer));
    }

    // Compute kernel
    const auto compute_named_compile_args = operations::experimental::ccl::detail::get_ring_compute_named_compile_args(
        input_cb_index,
        intermediate_cb_index,
        intermediate_2_cb_index,
        compute_output_cb_index,
        tile_granularity,
        ring_size,
        input_tensor_B,
        slice_C,
        fuse_op);

    const std::string compute_kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/kernels/ring_reduction.cpp";

    const size_t compute_kernel_index = desc.kernels.size();
    {
        tt::tt_metal::KernelDescriptor compute;
        compute.kernel_source = compute_kernel_path;
        compute.core_ranges = sender_worker_core_range_set;
        compute.named_compile_time_args = sorted_named_args(compute_named_compile_args);
        compute.config = tt::tt_metal::ComputeConfigDescriptor{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
        };
        desc.kernels.push_back(std::move(compute));
    }

    auto worker_core_iter = sender_worker_core_range_set.ranges().cbegin();
    auto mux_core_iter = mux_core_range_set.ranges().cbegin();
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            CoreCoord mux_virtual_core = CoreCoord{0, 0};
            if (mux_connection_valid(dir) && num_mux_cores_per_direction_per_link) {
                auto mux_logical_core = *((mux_core_iter++)->begin());
                mux_virtual_core = mesh_device->worker_core_from_logical_core(mux_logical_core);

                // Create the V2 mux kernel on this core, forwarding toward this direction's neighbor
                // (forward_coord when dir==1, backward_coord when dir==0).
                const auto src_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                const auto dst_node_id =
                    mesh_device->get_fabric_node_id(dir ? forward_coord.value() : backward_coord.value());
                tt::tt_fabric::add_fabric_mux_v2_to_program(
                    *mesh_device, desc, mux_config, mux_logical_core, src_node_id, dst_node_id, link);
            }

            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                auto core = *((worker_core_iter++)->begin());
                CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

                // FWD core needs BWD core coordinate (and vice-versa) to send sem incrs in 2nd last iter
                uint32_t opposite_mux_core_offset =
                    (link * num_cores_per_link) +
                    ((1 - dir) * (num_mux_cores_per_direction_per_link + num_workers_per_direction));
                uint32_t opposite_core_idx = opposite_mux_core_offset + num_mux_cores_per_direction_per_link + worker;
                auto opposite_core = all_cores[opposite_core_idx];
                auto opposite_core_coord = mesh_device->worker_core_from_logical_core(opposite_core);

                uint32_t worker_id = (link * num_workers_per_direction) + worker;
                uint32_t num_workers = num_links * num_workers_per_direction;

                const auto
                    [unit_start,
                     unit_end,
                     start_tiles_read,
                     start_tiles_to_read,
                     start_pages_read_in_row,
                     start_row_offset] =
                        ttnn::experimental::ccl::reduce_scatter_get_worker_split(
                            worker_id,
                            num_workers,
                            input_tensor_B,
                            slice_C,
                            /*allow_unit_major=*/!per_batch_traversals,
                            output_batch_num_pages,
                            output_channel_num_pages,
                            slice_Wt,
                            input_tensor_Wt,
                            normalized_dim);

                // Each slice is processed in the (batch, channel) units this worker owns,
                // all of them inside every ring step -- or, fused with a batched producer, one batch's units
                // per traversal
                uint32_t tiles_per_worker_per_repeat = start_tiles_to_read - start_tiles_read;
                uint32_t num_repeats = per_batch_traversals ? slice_C : (unit_end - unit_start);
                uint32_t chunks_per_sync_val =
                    chunks_per_sync.value_or(ttnn::experimental::ccl::reduce_scatter_default_chunks_per_sync(
                        topology, tiles_per_worker_per_repeat, num_repeats, tile_granularity));
                if (!chunks_per_sync.has_value() && !fuse_op) {
                    // The dims 1-3 kernels carry the worker's whole share of the slice per step; see the
                    // constants' comments for why their default interval is capped, why a short step syncs
                    // on every chunk, and why the fused path is exempt.
                    const uint32_t chunks_per_step = ttnn::experimental::ccl::reduce_scatter_chunks_per_step(
                        tiles_per_worker_per_repeat, num_repeats, tile_granularity);
                    chunks_per_sync_val =
                        chunks_per_step <= ttnn::experimental::ccl::RING_UNIT_STEP_SHORT_STEP_CHUNKS
                            ? 1
                            : std::min(
                                  chunks_per_sync_val, ttnn::experimental::ccl::RING_UNIT_STEP_MAX_CHUNKS_PER_SYNC);
                }
                log_trace(tt::LogOp, "DEBUG: chunks_per_sync_val: {}", chunks_per_sync_val);

                std::vector<uint32_t> reader_rt_args = {
                    dir,                      // direction
                    chunks_per_sync_val,      // chunks_per_sync
                    start_tiles_read,         // start_tiles_read
                    start_tiles_to_read,      // start_tiles_to_read
                    start_pages_read_in_row,  // start_pages_read_in_row
                    start_row_offset,         // start_row_offset
                    unit_start,               // unit_start
                    unit_end,                 // unit_end
                };
                if (fuse_op) {
                    fused_op_signaler->push_reduce_scatter_fused_op_rt_args(reader_rt_args);
                }

                desc.kernels[reader_kernel_index].runtime_args.emplace_back(core, reader_rt_args);

                // Writer RT args
                std::vector<uint32_t> writer_rt_args = {
                    virtual_core.x,                                              // this core.x
                    virtual_core.y,                                              // this core.y
                    opposite_core_coord.x,                                       // opposite direction core.x
                    opposite_core_coord.y,                                       // opposite direction core.y
                    barrier_semaphore.has_value() && !using_persistent_buffers,  // use_barrier_sem
                    dir,                                                         // direction
                    chunks_per_sync_val,                                         // chunks_per_sync
                    start_pages_read_in_row,                                     // start_pages_read_in_row
                    start_row_offset,                                            // start_row_offset
                    start_tiles_read,                                            // start_tiles_read
                    start_tiles_to_read,                                         // tiles_to_read
                    unit_start,                                                  // unit_start
                    unit_end,                                                    // unit_end
                };
                if (num_mux_cores_per_direction_per_link) {
                    // V2 fabric mux client connection: this worker is channel `worker` on its
                    // direction's mux. Two per-worker semaphores (flow control + teardown) back the
                    // connection; append_client_connection_rt_args serializes exactly the client args
                    // the device-side FabricMuxV2Sender::build_from_args expects.
                    const auto flow_control_sem_id =
                        ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                    const auto teardown_sem_id =
                        ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                    mux_config.append_client_connection_rt_args(
                        mux_virtual_core,
                        static_cast<uint8_t>(worker),
                        tt::tt_fabric::FabricMuxV2Config::ClientSemaphores{
                            .flow_control_sem_id = flow_control_sem_id,
                            .teardown_sem_id = teardown_sem_id,
                        },
                        writer_rt_args);
                }
                if (!num_mux_cores_per_direction_per_link) {
                    if (dir) {  // forward
                        writer_rt_args.push_back(forward_coord.has_value());
                        if (forward_coord.has_value()) {
                            const auto src_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                            const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                            tt::tt_fabric::append_fabric_connection_rt_args(
                                *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, core, writer_rt_args);
                        }
                        writer_rt_args.push_back(false);
                    } else {
                        writer_rt_args.push_back(false);
                        writer_rt_args.push_back(backward_coord.has_value());
                        if (backward_coord.has_value()) {
                            const auto src_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                            const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                            tt::tt_fabric::append_fabric_connection_rt_args(
                                *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, core, writer_rt_args);
                        }
                    }
                }
                desc.kernels[writer_kernel_index].runtime_args.emplace_back(core, writer_rt_args);

                std::vector<uint32_t> compute_rt_args = {
                    start_tiles_read,     // start_tiles_read
                    start_tiles_to_read,  // start_tiles_to_read
                    dir,                  // dir
                    unit_start,           // unit_start
                    unit_end};            // unit_end
                desc.kernels[compute_kernel_index].runtime_args.emplace_back(core, compute_rt_args);
            }
        }
    }

    tt::tt_metal::KernelDescriptor::RTArgList common_args;
    append_reduce_scatter_common_args(
        common_args,
        barrier_semaphore,
        semaphore,
        input_tensor,
        intermediate_tensor,
        output_tensor,
        penult_intermediate_tensor);
    desc.kernels[reader_kernel_index].emplace_common_runtime_args(common_args);
    desc.kernels[writer_kernel_index].emplace_common_runtime_args(common_args);
    return ReduceScatterDescriptorArtifacts{
        .reader_kernel_index = reader_kernel_index,
        .writer_kernel_index = writer_kernel_index,
    };
}

void apply_ring_reduce_scatter_semaphore_args(
    tt::tt_metal::Program& program,
    const ReduceScatterDescriptorArtifacts& artifacts,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore) {
    using Args = ttnn::ccl::ReduceScatterCommonArgs;
    const auto semaphore_args = reduce_scatter_semaphore_args(barrier_semaphore, semaphore);
    for (const size_t kernel_index : {artifacts.reader_kernel_index, artifacts.writer_kernel_index}) {
        auto& common_args = tt::tt_metal::GetCommonRuntimeArgs(program, kernel_index);
        std::copy(semaphore_args.begin(), semaphore_args.end(), common_args.data() + Args::barrier);
    }
}

}  // namespace ttnn

// Implementations for the prim namespace - wrappers to ttnn namespace functions
namespace ttnn::experimental::prim {

ReduceScatterDescriptorArtifacts build_ring_reduce_scatter_minimal_async_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const std::optional<Tensor>& penult_intermediate_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    return ::ttnn::build_ring_reduce_scatter_minimal_async_program_descriptor(
        desc,
        input_tensor,
        intermediate_tensor,
        penult_intermediate_tensor,
        sender_device_coord,
        forward_coord,
        backward_coord,
        output_tensor,
        dim,
        num_links,
        ring_size,
        ring_index,
        topology,
        semaphore,
        barrier_semaphore,
        using_persistent_buffers,
        sub_device_id,
        fused_op_signaler,
        chunks_per_sync,
        num_workers_per_direction_opt,
        num_buffers_per_channel,
        core_grid_offset,
        compute_kernel_config);
}

void apply_ring_reduce_scatter_semaphore_args(
    tt::tt_metal::Program& program,
    const ReduceScatterDescriptorArtifacts& artifacts,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore) {
    ::ttnn::apply_ring_reduce_scatter_semaphore_args(program, artifacts, barrier_semaphore, semaphore);
}

}  // namespace ttnn::experimental::prim
