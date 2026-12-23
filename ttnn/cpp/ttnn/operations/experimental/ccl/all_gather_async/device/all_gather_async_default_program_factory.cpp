// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_async_default_program_factory.hpp"
#include <algorithm>
#include <array>
#include <set>

#include <fmt/format.h>

#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/ccl/sharding_addrgen_helper.hpp"
#include "ttnn/operations/experimental/ccl/composite_common.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn {

using namespace ccl;

namespace {

// barrier, semaphore_0, semaphore_1: the last three AllGatherCommonArgs slots.
std::array<uint32_t, 3> all_gather_semaphore_args(
    const std::optional<GlobalSemaphore>& barrier_semaphore, const std::vector<GlobalSemaphore>& semaphore) {
    return {
        barrier_semaphore.has_value() ? static_cast<uint32_t>(barrier_semaphore->address()) : 0u,
        static_cast<uint32_t>(semaphore.at(0).address()),
        static_cast<uint32_t>(semaphore.at(1).address()),
    };
}

uint32_t all_gather_async_core_count_per_link(
    uint32_t num_workers_per_direction,
    uint32_t num_directions_per_link,
    uint32_t num_mux_cores_per_direction_per_link) {
    return (num_workers_per_direction + num_mux_cores_per_direction_per_link) * num_directions_per_link;
}

uint32_t default_workers(
    const MeshDevice& mesh_device,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    ccl::Topology topology,
    uint32_t output_data_size_bytes,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t num_directions_per_link,
    uint32_t num_mux_cores_per_direction_per_link,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    auto sd_id = sub_device_id.value_or(mesh_device.get_sub_device_ids().at(0));
    auto subdevice_core_range_set = mesh_device.worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);
    if (sub_core_grid.has_value()) {
        subdevice_core_range_set = subdevice_core_range_set.intersection(sub_core_grid.value());
    }
    uint32_t num_cores = subdevice_core_range_set.num_cores();
    // Above 4 workers we start getting performance drops, so we limit to 4 workers or less, depending on the number of
    // available cores This was determined by the sweep
    // tests/ttnn/multidevice_perf_tests/sweep_all_gather_hyperparameters_T3K.py
    ttsl::SmallVector<uint32_t> candidate_worker_counts;
    // if per link data moved is greater than 0.25 MB, we search greedily for 4 workers, otherwise we search greedily
    // for 2 workers. for ring, half the data is moved per link, so we divide by 2
    double data_moved_per_link_bytes = double(output_data_size_bytes) * (ring_size - 1) / ring_size / num_links /
                                       (topology == ccl::Topology::Ring ? 2 : 1);
    // At a single packet size (4KB) we should just have one worker with the optimal packet size and save on mux
    // overheads At 256KB we observe that the perf improves if we have four workers per link
    constexpr double DATA_THRESHOLD = 256.0 * 1024;
    constexpr double SINGLE_PACKET_THRESHOLD = 4.0 * 1024;
    if (data_moved_per_link_bytes > DATA_THRESHOLD) {
        candidate_worker_counts = {4, 2, 1};
    } else if (data_moved_per_link_bytes <= SINGLE_PACKET_THRESHOLD) {
        candidate_worker_counts = {1};
    } else {
        candidate_worker_counts = {2, 1};
    }
    for (auto worker_count : candidate_worker_counts) {
        uint32_t core_count =
            num_links * all_gather_async_core_count_per_link(
                            worker_count, num_directions_per_link, num_mux_cores_per_direction_per_link);
        if (num_cores >= core_count) {
            log_trace(
                tt::LogOp,
                "data_moved_per_link_bytes: {} and worker_count: {}",
                data_moved_per_link_bytes,
                worker_count);
            return worker_count;
        }
    }
    TT_THROW(
        "Not enough cores available on the subdevice or device for the requested match the number of links {}",
        num_links);
}

// What the minimal default all-gather's program on one device is built from, whichever builder makes it.
struct MinimalDefaultConfig {
    // Worker and mux cores, flat per link: [dir 0: mux, workers][dir 1: mux, workers], no mux with one worker.
    uint32_t num_workers_per_direction;
    uint32_t num_mux_cores_per_direction_per_link;
    uint32_t num_cores_per_link;
    std::vector<CoreCoord> all_cores;

    uint32_t page_size;
    uint32_t num_tiles_to_write_per_packet;
    uint32_t cb_num_pages;
    tt::DataFormat data_format;

    uint32_t num_targets_forward;
    uint32_t num_targets_backward;
    std::array<uint32_t, 2> unicast_forward_args;
    std::array<uint32_t, 2> unicast_backward_args;
    std::array<uint32_t, 6> barrier_mcast_forward_args;
    std::array<uint32_t, 6> barrier_mcast_backward_args;
    uint32_t barrier_target_count;

    uint32_t normalized_dim;
    uint32_t batch_head_size;
    uint32_t input_tensor_Wt;
    uint32_t input_tensor_C;
    uint32_t output_tensor_Wt;
    uint32_t output_tensor_C;
};

MinimalDefaultConfig get_minimal_default_config(
    const Tensor& input_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    const Tensor& output_tensor,
    const int32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    ccl::Topology topology,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<uint32_t> num_workers_per_direction_opt,
    const CoreCoord core_grid_offset,
    const bool reverse_order,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    // Tensor Info
    TT_FATAL(input_tensor.is_allocated(), "Input tensor buffer is null");
    TT_FATAL(output_tensor.is_allocated(), "Output tensor buffer is null");
    const auto& input_tensor_shape = input_tensor.padded_shape();
    const auto& output_tensor_shape = output_tensor.padded_shape();
    auto* mesh_device = input_tensor.device();
    TT_FATAL(mesh_device != nullptr, "Mesh device not found");

    // When reverse_order is enabled, tensor width must be divisible by 32*num_devices for proper sharding
    if (reverse_order) {
        uint32_t tensor_width = output_tensor_shape[3];
        uint32_t required_divisor = 32 * ring_size;
        TT_FATAL(
            tensor_width % required_divisor == 0,
            "When reverse_order=true, tensor width ({}) must be divisible by 32*num_devices (32*{} = {})",
            tensor_width,
            ring_size,
            required_divisor);
    }

    // op hyperparams
    uint32_t num_directions_per_link = 2;
    uint32_t num_mux_cores_per_direction_per_link = 1;
    if (num_workers_per_direction_opt.has_value() && num_workers_per_direction_opt.value() == 1) {
        num_mux_cores_per_direction_per_link = 0;
    }
    // Get worker cores
    // 2 senders (reader + writer) per direction (forward, reverse_order) per link
    // The packed size of the spec, which fixes the default worker count.
    uint32_t output_data_size_bytes = output_tensor.tensor_spec().compute_packed_buffer_size_bytes();
    uint32_t num_workers_per_direction = num_workers_per_direction_opt.value_or(default_workers(
        *mesh_device,
        sub_device_id,
        topology,
        output_data_size_bytes,
        num_links,
        ring_size,
        num_directions_per_link,
        num_mux_cores_per_direction_per_link,
        sub_core_grid));
    if (num_workers_per_direction == 1) {
        num_mux_cores_per_direction_per_link = 0;
    }
    uint32_t num_cores_per_link = all_gather_async_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);

    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);

    [[maybe_unused]] bool is_first_chip = ring_index == 0;
    [[maybe_unused]] bool is_last_chip = ring_index == ring_size - 1;
    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    // Get OP Config, topology config
    uint32_t page_size = input_tensor.mesh_buffer().page_size();
    auto [num_targets_forward, num_targets_backward] =
        ccl::get_forward_backward_line_mcast_distance(ring_size, ring_index, topology, false);
    auto [unicast_forward_args, unicast_backward_args] = ccl::get_forward_backward_line_unicast_configuration(
        sender_device_coord, forward_coord, backward_coord, mesh_device);
    const bool use_fabric_2d_neighbor_barrier =
        topology == ccl::Topology::Linear &&
        tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device));
    // A logical line can turn when it is embedded in a 2D physical mesh (for example QB 1x4 on its
    // four-chip cycle). A single Fabric multicast range cannot describe that turn: its hop range
    // continues in the physical direction selected by the first neighbor. The all-gather data path
    // already store-and-forwards through immediate neighbors, so its startup barrier only needs to
    // prove that those immediate neighbors have reached their worker kernels. Keep the full-range
    // barrier for 1D Fabric and use terminal one-hop ranges for Fabric2D.
    const uint32_t barrier_targets_forward =
        use_fabric_2d_neighbor_barrier ? std::min(num_targets_forward, 1u) : num_targets_forward;
    const uint32_t barrier_targets_backward =
        use_fabric_2d_neighbor_barrier ? std::min(num_targets_backward, 1u) : num_targets_backward;
    auto [barrier_mcast_forward_args, barrier_mcast_backward_args] = ccl::get_forward_backward_line_mcast_configuration(
        sender_device_coord,
        forward_coord,
        backward_coord,
        topology == ccl::Topology::Linear ? barrier_targets_forward
                                          : (use_fabric_2d_neighbor_barrier ? 1u : ring_size - 1),
        topology == ccl::Topology::Linear ? barrier_targets_backward
                                          : (use_fabric_2d_neighbor_barrier ? 1u : ring_size - 1),
        mesh_device);

    [[maybe_unused]] const auto [all_core_range, all_cores] = ttnn::ccl::choose_worker_cores(
        num_links, num_cores_per_link, mesh_device, sub_device_id, core_grid_offset, sub_core_grid);

    // L1 Scratch CB Creation
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    uint32_t l1_scratch_cb_page_size_bytes = page_size;
    TT_FATAL(
        packet_size_bytes >= l1_scratch_cb_page_size_bytes,
        "Fabric packet size ({} bytes) must be >= tensor page size ({} bytes). "
        "Increase max_packet_payload_size_bytes in FabricRouterConfig.",
        packet_size_bytes,
        l1_scratch_cb_page_size_bytes);

    // scatter-write currently supports 4 distinct noc addresses
    uint32_t max_target_noc_addresses_per_packet = 4;

    // for bfloat8_b, tile_num_per_link=6, we would need to send 2 packages, but they can be of size 3 instead of 4
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_cb_page_size_bytes;
    uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);
    uint32_t cb_num_pages = 3 * num_tiles_to_write_per_packet;  // triple buffering
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    auto map_nd_to_4d = [&]() {
        // Here we do a couple of tricks so that the kernels can handle ND tensors
        // implicitly reshape lower dims so it is treated as 4D
        uint32_t batch_head_size =
            std::accumulate(input_tensor_shape.cbegin(), input_tensor_shape.cend() - 2, 1, std::multiplies<uint32_t>());

        auto [normalized_dim, rank_diff] = composite_common::normalize_dim_4d(dim, input_tensor_shape.rank());

        // if the gather dim is 4D normalized to 0,2,3 we can proceed as if nothing has changed
        // if not we have to roll up the lower dims from the gather dim up to 1 into C and gather on 1.
        uint32_t c_includes_dim;
        if (rank_diff >= 1 && dim <= rank_diff) {
            // gather dim to rank-3 accumulated into C
            c_includes_dim = dim;
            normalized_dim = 1;
        } else {
            // C will be 4D normalized dim 1
            c_includes_dim = 1 + rank_diff;
        }

        uint32_t input_tensor_C = std::accumulate(
            input_tensor_shape.view().rbegin() + 2,
            input_tensor_shape.view().rend() - c_includes_dim,
            1,
            std::multiplies<uint32_t>());

        uint32_t output_tensor_C = std::accumulate(
            output_tensor_shape.view().rbegin() + 2,
            output_tensor_shape.view().rend() - c_includes_dim,
            1,
            std::multiplies<uint32_t>());

        return std::make_tuple(normalized_dim, batch_head_size, input_tensor_C, output_tensor_C);
    };

    auto map_2d_to_4d = [&]() {
        const uint32_t normalized_dim = std::get<0>(composite_common::normalize_dim_4d(dim, input_tensor_shape.rank()));
        constexpr uint32_t input_tensor_C = 1, output_tensor_C = 1, batch_head_size = 1;

        return std::make_tuple(normalized_dim, batch_head_size, input_tensor_C, output_tensor_C);
    };

    const auto [normalized_dim, batch_head_size, input_tensor_C, output_tensor_C] =
        (input_tensor_shape.rank() == 2) ? map_2d_to_4d() : map_nd_to_4d();

    // A page is one tile: every tile count comes from the tensor's own tile shape (tiny tiles included).
    // The workers split input_Ht * input_Wt pages and the per-chip offsets use the same counts.
    const auto tile_shape = input_tensor.tensor_spec().tile().get_tile_shape();
    const uint32_t tile_height = tile_shape[0];
    const uint32_t tile_width = tile_shape[1];
    // Only check tile alignment for the dimension being all-gathered
    uint32_t rank = input_tensor_shape.rank();
    if (dim == rank - 1) {
        TT_FATAL(
            !(input_tensor_shape[-1] % tile_width),
            "Input tensor width must be tile-aligned when all-gathering along width");
        TT_FATAL(
            !(output_tensor_shape[-1] % tile_width),
            "Output tensor width must be tile-aligned when all-gathering along width");
    } else if (dim == rank - 2) {
        TT_FATAL(
            !(input_tensor_shape[-2] % tile_height),
            "Input tensor height must be tile-aligned when all-gathering along height");
        TT_FATAL(
            !(output_tensor_shape[-2] % tile_height),
            "Output tensor height must be tile-aligned when all-gathering along height");
    }

    uint32_t input_tensor_Wt = input_tensor_shape[-1] / tile_width;

    uint32_t output_tensor_Wt = output_tensor_shape[-1] / tile_width;

    return MinimalDefaultConfig{
        .num_workers_per_direction = num_workers_per_direction,
        .num_mux_cores_per_direction_per_link = num_mux_cores_per_direction_per_link,
        .num_cores_per_link = num_cores_per_link,
        .all_cores = all_cores,
        .page_size = page_size,
        .num_tiles_to_write_per_packet = num_tiles_to_write_per_packet,
        .cb_num_pages = cb_num_pages,
        .data_format = df,
        .num_targets_forward = static_cast<uint32_t>(num_targets_forward),
        .num_targets_backward = static_cast<uint32_t>(num_targets_backward),
        .unicast_forward_args = unicast_forward_args,
        .unicast_backward_args = unicast_backward_args,
        .barrier_mcast_forward_args = barrier_mcast_forward_args,
        .barrier_mcast_backward_args = barrier_mcast_backward_args,
        .barrier_target_count = use_fabric_2d_neighbor_barrier
                                    ? static_cast<uint32_t>((num_targets_forward != 0) + (num_targets_backward != 0))
                                    : ring_size - 1,
        .normalized_dim = normalized_dim,
        .batch_head_size = batch_head_size,
        .input_tensor_Wt = input_tensor_Wt,
        .input_tensor_C = input_tensor_C,
        .output_tensor_Wt = output_tensor_Wt,
        .output_tensor_C = output_tensor_C,
    };
}

}  // namespace

AllGatherDescriptorArtifacts build_all_gather_async_minimal_default_program_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    const int32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    bool using_persistent_buffers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<experimental::ccl::AllGatherFusedOpSignaler>& fused_op_signaler,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    const bool reverse_order,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    auto* mesh_device = input_tensor.device();
    constexpr uint32_t num_directions_per_link = 2;
    const MinimalDefaultConfig config = get_minimal_default_config(
        input_tensor,
        sender_device_coord,
        forward_coord,
        backward_coord,
        output_tensor,
        dim,
        num_links,
        ring_size,
        ring_index,
        topology,
        sub_device_id,
        num_workers_per_direction_opt,
        core_grid_offset,
        reverse_order,
        sub_core_grid);
    const uint32_t input_tensor_Ht = experimental::prim::all_gather_input_Ht(input_tensor);
    uint32_t num_buffers_full_size_channels = num_buffers_per_channel.value_or(1);

    /* All gather fusion */
    const bool fuse_op = fused_op_signaler.has_value();

    // Need a separate signaler for the sender workers, to handle the first tensor slice that is locally available
    std::optional<experimental::ccl::AllGatherFusedOpSignaler> fused_op_signaler_sender_workers;
    std::optional<experimental::ccl::AllGatherFusedOpSignaler> fused_op_signaler_forward;
    std::optional<experimental::ccl::AllGatherFusedOpSignaler> fused_op_signaler_backward;
    if (fuse_op) {
        fused_op_signaler_sender_workers = fused_op_signaler.value();
        fused_op_signaler_forward = fused_op_signaler.value();
        fused_op_signaler_backward = fused_op_signaler.value();
    }

    TT_FATAL(
        !((topology == ccl::Topology::Linear) && fuse_op), "linear is not support when using fused for all-gather");
    std::vector<CoreRange> sender_worker_core_ranges;
    sender_worker_core_ranges.reserve(num_links * num_directions_per_link * config.num_workers_per_direction);
    std::vector<CoreRange> mux_core_ranges;
    mux_core_ranges.reserve(num_links * num_directions_per_link);
    std::vector<CoreRange> termination_master_core_ranges;
    termination_master_core_ranges.reserve(num_links * num_directions_per_link);

    std::set<CoreRange> sender_forward_core_ranges;
    std::set<CoreRange> sender_backward_core_ranges;

    const auto mux_connection_valid = [&backward_coord, &forward_coord](const uint32_t dir) {
        return (dir && backward_coord.has_value()) || (!dir && forward_coord.has_value());
    };

    if (config.num_mux_cores_per_direction_per_link) {
        // collect cores
        uint32_t core_id = 0;
        for (uint32_t link = 0; link < num_links; link++) {
            for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
                const auto& mux_core = config.all_cores[core_id++];

                if (mux_connection_valid(dir)) {
                    mux_core_ranges.emplace_back(mux_core);
                }

                for (uint32_t worker = 0; worker < config.num_workers_per_direction; worker++) {
                    const auto& worker_core = config.all_cores[core_id++];

                    if (worker == 0) {
                        termination_master_core_ranges.emplace_back(worker_core);
                    }

                    if (dir) {
                        sender_forward_core_ranges.emplace(worker_core);
                    } else {
                        sender_backward_core_ranges.emplace(worker_core);
                    }
                    sender_worker_core_ranges.emplace_back(worker_core);
                }
            }
        }
    } else {
        // collect cores
        uint32_t core_id = 0;
        for (uint32_t link = 0; link < num_links; link++) {
            for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
                for (uint32_t worker = 0; worker < config.num_workers_per_direction; worker++) {
                    const auto& worker_core = config.all_cores[core_id++];

                    if (dir) {
                        sender_forward_core_ranges.emplace(worker_core);
                    } else {
                        sender_backward_core_ranges.emplace(worker_core);
                    }
                    sender_worker_core_ranges.emplace_back(worker_core);
                }
            }
        }
    }

    CoreRangeSet sender_worker_core_range_set = CoreRangeSet(sender_worker_core_ranges);
    CoreRangeSet mux_core_range_set = CoreRangeSet(mux_core_ranges);

    // CBs for transferring data between sender_reader and sender_writer
    uint32_t sender_cb_index = tt::CB::c_in0;
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = config.cb_num_pages * config.page_size,
        .core_ranges = sender_worker_core_range_set,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(sender_cb_index),
            .data_format = config.data_format,
            .page_size = config.page_size,
        }}},
    });

    bool input_is_sharded = input_tensor.is_sharded();
    bool output_is_sharded = output_tensor.is_sharded();

    tt::tt_metal::KernelDescriptor::Defines reader_compute_defines;
    tt::tt_metal::KernelDescriptor::Defines writer_compute_defines;

    if (input_is_sharded) {
        reader_compute_defines.emplace_back("INPUT_IS_SHARDED", "1");
    }
    if (output_is_sharded) {
        reader_compute_defines.emplace_back("OUTPUT_IS_SHARDED", "1");
        writer_compute_defines.emplace_back("OUTPUT_IS_SHARDED", "1");
    }
    if (config.num_mux_cores_per_direction_per_link) {
        writer_compute_defines.emplace_back("USE_WORKER_MUX", "1");
    }

    if (fuse_op) {
        auto sender_workers_forward = corerange_to_cores(sender_forward_core_ranges, std::nullopt, true);
        auto sender_workers_backward = corerange_to_cores(sender_backward_core_ranges, std::nullopt, true);
        fused_op_signaler_forward->init_all_gather(
            desc, mesh_device, sender_forward_core_ranges, sender_workers_forward);
        fused_op_signaler_backward->init_all_gather(
            desc, mesh_device, sender_backward_core_ranges, sender_workers_backward);
        fused_op_signaler_sender_workers->init_all_gather(
            desc, mesh_device, sender_forward_core_ranges, sender_workers_forward);
    }

    auto num_full_size_channels = config.num_workers_per_direction;
    auto num_header_only_channels = 0;
    size_t buffer_size_bytes_full_size_channel = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    // The mux's map goes in program-local L1 rather than at a fixed address, so it stays clear of persistent L1
    // (PrefetcherPipe rings) on the mux cores. Its addresses are offsets until the mux publishes the map's base.
    auto mux_kernel_config = tt::tt_fabric::FabricMuxConfig(
        *mesh_device,
        num_full_size_channels,
        num_header_only_channels,
        num_buffers_full_size_channels,
        0,
        buffer_size_bytes_full_size_channel,
        /*base_l1_address=*/0);
    if (!mux_core_range_set.empty()) {
        mux_kernel_config.place_in_program_local_l1(desc, mux_core_range_set);
    }

    // Create Reader Kernels
    std::vector<uint32_t> sender_reader_compile_args = {
        ring_size,                             // ring_size
        ring_index,                            // my_chip_id
        sender_cb_index,                       // cb_forward_id
        config.num_tiles_to_write_per_packet,  // num_tiles_to_write_per_packet
        config.page_size,                      // page_size
        config.num_targets_forward,            // num_slices_forward_direction
        config.num_targets_backward,           // num_slices_backward_direction
        static_cast<uint32_t>(topology),       // topology
        config.normalized_dim,                 // gather_dim
        config.batch_head_size,                // input_batch_head_count (product of the first two dims)
        config.input_tensor_Wt,                // input_tensor_Wt
        config.input_tensor_C,                 // input_tensor_C
        config.output_tensor_Wt,               // output_tensor_Wt
        config.output_tensor_C,                // output_tensor_C
        fuse_op,                               // fuse_op
        reverse_order,                         // reverse
    };
    if (input_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(input_tensor, sender_reader_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(input_tensor.mesh_tensor()).append_to(sender_reader_compile_args);
    }
    if (output_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(output_tensor, sender_reader_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(sender_reader_compile_args);
    }

    tt::tt_metal::KernelDescriptor reader_kernel_desc;
    reader_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/minimal_default_reader.cpp";
    reader_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel_desc.core_ranges = sender_worker_core_range_set;
    reader_kernel_desc.compile_time_args = std::move(sender_reader_compile_args);
    reader_kernel_desc.defines = std::move(reader_compute_defines);
    reader_kernel_desc.config = tt::tt_metal::ReaderConfigDescriptor{};
    const tt::tt_metal::KernelHandle reader_kernel_index = static_cast<tt::tt_metal::KernelHandle>(desc.kernels.size());
    desc.kernels.push_back(std::move(reader_kernel_desc));

    // Create Writer kernels
    std::vector<uint32_t> sender_writer_compile_args = {
        ring_size,                             // ring_size
        ring_index,                            // my_chip_id
        sender_cb_index,                       // cb_output_id
        config.num_tiles_to_write_per_packet,  // num_tiles_to_write_per_packet
        config.page_size,                      // page_size
        config.num_targets_forward,            // num_targets_forward_direction
        config.num_targets_backward,           // num_targets_backward_direction
        static_cast<uint32_t>(topology),       // topology
        config.normalized_dim,                 // gather_dim
        config.batch_head_size,                // input_batch_head_count (product of the first two dims)
        config.input_tensor_Wt,                // input_tensor_Wt
        config.input_tensor_C,                 // input_tensor_C
        config.output_tensor_Wt,               // output_tensor_Wt
        config.output_tensor_C,                // output_tensor_C
        fuse_op,                               // fuse_op
        reverse_order,                         // reverse
        config.barrier_target_count,           // barrier_target_count
    };

    if (config.num_mux_cores_per_direction_per_link) {
        ccl::fabric_mux_connection_ct_args(
            config.num_workers_per_direction,
            tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
            mux_kernel_config,
            sender_writer_compile_args);
    }

    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), config.unicast_forward_args.begin(), config.unicast_forward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(),
        config.barrier_mcast_forward_args.begin(),
        config.barrier_mcast_forward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(), config.unicast_backward_args.begin(), config.unicast_backward_args.end());
    sender_writer_compile_args.insert(
        sender_writer_compile_args.end(),
        config.barrier_mcast_backward_args.begin(),
        config.barrier_mcast_backward_args.end());

    if (output_is_sharded) {
        shard_builder::extend_sharding_compile_time_args(output_tensor, sender_writer_compile_args);
    } else {
        tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(sender_writer_compile_args);
    }

    tt::tt_metal::KernelDescriptor writer_kernel_desc;
    writer_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/minimal_default_writer.cpp";
    writer_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel_desc.core_ranges = sender_worker_core_range_set;
    writer_kernel_desc.compile_time_args = std::move(sender_writer_compile_args);
    writer_kernel_desc.defines = std::move(writer_compute_defines);
    writer_kernel_desc.config = tt::tt_metal::WriterConfigDescriptor{};
    const tt::tt_metal::KernelHandle writer_kernel_index = static_cast<tt::tt_metal::KernelHandle>(desc.kernels.size());
    desc.kernels.push_back(std::move(writer_kernel_desc));

    // create mux kernel
    std::optional<tt::tt_metal::KernelHandle> mux_kernel_index;
    if (config.num_mux_cores_per_direction_per_link) {
        tt::tt_metal::KernelDescriptor mux_kernel_desc;
        mux_kernel_desc.kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp";
        mux_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        mux_kernel_desc.core_ranges = mux_core_range_set;
        mux_kernel_desc.compile_time_args = mux_kernel_config.get_fabric_mux_compile_time_args();
        mux_kernel_desc.config = tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::RISCV_0_default,
        };
        mux_kernel_desc.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        mux_kernel_index = static_cast<tt::tt_metal::KernelHandle>(desc.kernels.size());
        desc.kernels.push_back(std::move(mux_kernel_desc));
    }
    auto worker_core_iter = sender_worker_core_range_set.ranges().cbegin();
    auto mux_core_iter = mux_core_range_set.ranges().cbegin();
    auto termination_master_core_iter = termination_master_core_ranges.cbegin();
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            CoreCoord termination_master_logical_core = {0, 0};
            CoreCoord mux_virtual_core = {0, 0};
            if (config.num_mux_cores_per_direction_per_link) {
                if (mux_connection_valid(dir)) {
                    auto mux_logical_core = *((mux_core_iter++)->begin());
                    mux_virtual_core = mesh_device->worker_core_from_logical_core(mux_logical_core);

                    std::vector<uint32_t> mux_rt_args = {};
                    const auto src_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                    if (dir) {  // forward
                        const auto dst_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                        mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args<tt::tt_metal::ProgramDescriptor>(
                            *mesh_device, src_node_id, dst_node_id, link, desc, mux_logical_core);
                    } else {
                        const auto dst_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                        mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args<tt::tt_metal::ProgramDescriptor>(
                            *mesh_device, src_node_id, dst_node_id, link, desc, mux_logical_core);
                    }
                    desc.kernels[mux_kernel_index.value()].runtime_args.emplace_back(
                        mux_logical_core, std::move(mux_rt_args));
                }

                termination_master_logical_core = *((termination_master_core_iter++)->begin());
            }
            for (uint32_t worker = 0; worker < config.num_workers_per_direction; worker++) {
                auto core = *((worker_core_iter++)->begin());
                CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
                CoreCoord supplemental_core = config.all_cores
                                                  [(link * config.num_cores_per_link) +
                                                   ((1 - dir) * (config.num_mux_cores_per_direction_per_link +
                                                                 config.num_workers_per_direction)) +
                                                   config.num_mux_cores_per_direction_per_link + worker];
                CoreCoord opposite_core_coord = mesh_device->worker_core_from_logical_core(supplemental_core);

                // The workers derive their tile ranges on device from the common row count
                // (all_gather_worker_split.hpp); a pinned chunks_per_sync passes through, 0 means derive.
                uint32_t global_worker_id = (link * config.num_workers_per_direction) + worker;
                uint32_t global_worker_count = num_links * config.num_workers_per_direction;
                uint32_t chunks_per_sync_val = chunks_per_sync.value_or(0);

                uint32_t self_write_done_semaphore = 0;
                if (fuse_op) {
                    self_write_done_semaphore =
                        ttnn::experimental::ccl::add_semaphore_descriptor(desc, CoreRangeSet(CoreRange(core)));
                }

                std::vector<uint32_t> reader_rt_args = {
                    dir,                  // direction RT ARG
                    global_worker_id,     // global_worker_id RT ARG
                    global_worker_count,  // global_worker_count RT ARG
                    chunks_per_sync_val,  // chunks_per_sync RT ARG (0 = derive on device)
                };
                if (input_is_sharded) {
                    shard_builder::extend_sharding_run_time_args(input_tensor, reader_rt_args);
                }
                if (output_is_sharded) {
                    shard_builder::extend_sharding_run_time_args(output_tensor, reader_rt_args);
                }
                if (fuse_op) {
                    reader_rt_args.push_back(self_write_done_semaphore);
                    if (dir) {
                        fused_op_signaler_forward->push_all_gather_fused_op_rt_args(
                            reader_rt_args,
                            config.num_workers_per_direction * num_links,
                            worker + (link * config.num_workers_per_direction),
                            1);
                    } else {
                        fused_op_signaler_backward->push_all_gather_fused_op_rt_args(
                            reader_rt_args,
                            config.num_workers_per_direction * num_links,
                            worker + (link * config.num_workers_per_direction),
                            0);
                    }
                }
                desc.kernels[reader_kernel_index].runtime_args.emplace_back(core, std::move(reader_rt_args));

                CoreCoord termination_master_virtual_core =
                    mesh_device->worker_core_from_logical_core(termination_master_logical_core);

                std::vector<uint32_t> writer_rt_args = {
                    virtual_core.x,                                              // out_ready_sem_noc0_x
                    virtual_core.y,                                              // out_ready_sem_noc0_y
                    barrier_semaphore.has_value() && !using_persistent_buffers,  // use synchronize barrier semaphore
                    opposite_core_coord.x,                                       // opposite_core_sem_noc0_x
                    opposite_core_coord.y,                                       // opposite_core_sem_noc0_y
                    dir,                                                         // direction
                    global_worker_id,                                            // global_worker_id
                    global_worker_count,                                         // global_worker_count
                    chunks_per_sync_val};                                        // chunks_per_sync (0 = derive)

                if (config.num_mux_cores_per_direction_per_link) {
                    ccl::fabric_mux_connection_rt_args(
                        mux_connection_valid(dir),
                        worker == 0,
                        tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                        mux_virtual_core,
                        worker,
                        core,
                        mux_kernel_config,
                        desc,
                        termination_master_virtual_core,
                        writer_rt_args);
                }

                if (output_is_sharded) {
                    shard_builder::extend_sharding_run_time_args(output_tensor, writer_rt_args);
                }
                if (!config.num_mux_cores_per_direction_per_link) {
                    if (dir) {  // forward
                        writer_rt_args.push_back(false);
                        writer_rt_args.push_back(backward_coord.has_value());
                        if (backward_coord.has_value()) {
                            const auto src_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                            const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                            tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                                *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, core, writer_rt_args);
                        }
                    } else {
                        writer_rt_args.push_back(forward_coord.has_value());
                        if (forward_coord.has_value()) {
                            const auto src_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
                            const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                            tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                                *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, core, writer_rt_args);
                        }
                        writer_rt_args.push_back(false);
                    }
                }

                if (fuse_op) {
                    writer_rt_args.push_back(self_write_done_semaphore);
                    fused_op_signaler_sender_workers->push_all_gather_fused_op_rt_args(
                        writer_rt_args,
                        config.num_workers_per_direction * num_links,
                        worker + (link * config.num_workers_per_direction),
                        1);
                }
                desc.kernels[writer_kernel_index].runtime_args.emplace_back(core, std::move(writer_rt_args));
            }
        }
    }

    // Common args, in AllGatherCommonArgs order: input, output, barrier, sem0, sem1. The tensor addresses are buffer
    // bindings (patched by the framework on cache hits). The semaphore addresses come from the caller, who may cycle
    // them between calls, and are not in the program hash: the caller re-applies them on every cache hit with
    // apply_all_gather_async_minimal_default_semaphore_args().
    const auto semaphore_args = all_gather_semaphore_args(barrier_semaphore, semaphore);
    for (const size_t kernel_index : {reader_kernel_index, writer_kernel_index}) {
        tt::tt_metal::KernelDescriptor::RTArgList common_args;
        common_args.reserve(ttnn::ccl::AllGatherCommonArgs::count);
        common_args.push_back(input_tensor.mesh_tensor());
        common_args.push_back(output_tensor.mesh_tensor());
        for (const uint32_t semaphore_arg : semaphore_args) {
            common_args.push_back(semaphore_arg);  // smuggled-rta-ok: re-applied via
                                                   // apply_all_gather_async_minimal_default_semaphore_args()
        }
        common_args.push_back(input_tensor_Ht);  // smuggled-rta-ok: runtime row count, override
        desc.kernels[kernel_index].emplace_common_runtime_args(common_args);
    }

    return AllGatherDescriptorArtifacts{
        .reader_kernel_index = reader_kernel_index,
        .writer_kernel_index = writer_kernel_index,
    };
}

void apply_all_gather_async_minimal_default_semaphore_args(
    tt::tt_metal::Program& program,
    const AllGatherDescriptorArtifacts& artifacts,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    const std::vector<GlobalSemaphore>& semaphore) {
    using Args = ttnn::ccl::AllGatherCommonArgs;
    static_assert(
        Args::semaphore_0 == Args::barrier + 1 && Args::semaphore_1 == Args::barrier + 2 &&
        Args::input_Ht == Args::barrier + 3 && Args::count == Args::barrier + 4);
    const auto semaphore_args = all_gather_semaphore_args(barrier_semaphore, semaphore);
    for (const size_t kernel_index : {artifacts.reader_kernel_index, artifacts.writer_kernel_index}) {
        auto& common_args = tt::tt_metal::GetCommonRuntimeArgs(program, kernel_index);
        std::copy(semaphore_args.begin(), semaphore_args.end(), common_args.data() + Args::barrier);
    }
}

namespace experimental::prim {

uint32_t all_gather_input_Ht(const Tensor& input) {
    // The tensor's own tile height: a 16x32-tiled plane holds twice the pages of a 32x32-tiled one.
    return input.padded_shape()[-2] / input.tensor_spec().tile().get_height();
}

uint32_t all_gather_async_num_workers_per_direction(
    const AllGatherAsyncParams& operation_attributes, const Tensor& input, uint32_t output_data_size_bytes) {
    if (operation_attributes.num_workers_per_link.has_value()) {
        return *operation_attributes.num_workers_per_link;
    }
    return default_workers(
        *input.device(),
        operation_attributes.sub_device_id,
        operation_attributes.topology,
        output_data_size_bytes,
        operation_attributes.num_links,
        operation_attributes.ring_size,
        /*num_directions_per_link=*/2,
        /*num_mux_cores_per_direction_per_link=*/1,
        operation_attributes.sub_core_grid);
}

namespace {

const tt::tt_metal::KernelSpecName READER{"reader"};
const tt::tt_metal::TensorParamName INPUT{"input"};
const tt::tt_metal::TensorParamName OUTPUT{"output"};
const tt::tt_metal::GlobalSemaphoreParamName SEMAPHORE_0{"semaphore_0"};
const tt::tt_metal::GlobalSemaphoreParamName SEMAPHORE_1{"semaphore_1"};
const tt::tt_metal::GlobalSemaphoreParamName BARRIER{"barrier"};

constexpr uint32_t num_directions_per_link = 2;  // 0 = forward, 1 = backward

// One writer kernel per (link, dir): each binds its own fabric mux or connection.
tt::tt_metal::KernelSpecName writer_name(uint32_t link, uint32_t dir) {
    return tt::tt_metal::KernelSpecName{fmt::format("writer_link{}_dir{}", link, dir)};
}

bool uses_barrier_semaphore(const AllGatherAsyncParams& operation_attributes) {
    return operation_attributes.barrier_semaphore.has_value() && !operation_attributes.using_persistent_buffers;
}

// The run args a cache hit refreshes: the tensors, the caller's semaphores, which may cycle between calls, and the row
// count, which the program hash leaves out.
tt::tt_metal::ProgramRunArgs per_call_run_args(
    const AllGatherAsyncParams& operation_attributes, const Tensor& input_tensor, const Tensor& output_tensor) {
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    run_args.global_semaphore_args.emplace(SEMAPHORE_0, std::cref(operation_attributes.semaphore.at(0)));
    run_args.global_semaphore_args.emplace(SEMAPHORE_1, std::cref(operation_attributes.semaphore.at(1)));
    if (uses_barrier_semaphore(operation_attributes)) {
        run_args.global_semaphore_args.emplace(BARRIER, std::cref(*operation_attributes.barrier_semaphore));
    }
    const uint32_t input_tensor_Ht = all_gather_input_Ht(input_tensor);
    run_args.kernel_run_args.push_back(tt::tt_metal::KernelRunArgs{
        .kernel = READER, .common_runtime_arg_values = {{"input_tensor_Ht", input_tensor_Ht}}});
    for (uint32_t link = 0; link < operation_attributes.num_links; ++link) {
        for (uint32_t dir = 0; dir < num_directions_per_link; ++dir) {
            run_args.kernel_run_args.push_back(tt::tt_metal::KernelRunArgs{
                .kernel = writer_name(link, dir), .common_runtime_arg_values = {{"input_tensor_Ht", input_tensor_Ht}}});
        }
    }
    return run_args;
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_default_program_at(
    const AllGatherAsyncParams& operation_attributes,
    const ttnn::MeshCoordinate& coord,
    const Tensor& input_tensor,
    const Tensor& output_tensor) {
    using tt::tt_metal::AddRuntimeArgsForNode;
    using tt::tt_metal::DFBBinding;
    using tt::tt_metal::DFBEndpointType;
    using tt::tt_metal::GlobalSemaphoreBinding;
    using tt::tt_metal::GlobalSemaphoreParameter;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;

    const tt::tt_metal::DFBSpecName IN0{"in0"};

    const auto topology = operation_attributes.topology;
    const uint32_t num_links = operation_attributes.num_links;
    const uint32_t ring_size = operation_attributes.ring_size;
    const auto forward_coord =
        get_physical_neighbor_from_physical_coord(input_tensor, coord, 1, topology, operation_attributes.cluster_axis);
    const auto backward_coord =
        get_physical_neighbor_from_physical_coord(input_tensor, coord, -1, topology, operation_attributes.cluster_axis);
    TT_FATAL(
        forward_coord.has_value() || backward_coord.has_value(), "all_gather_async: device {} has no neighbor", coord);
    const uint32_t ring_index =
        get_linearized_index_from_physical_coord(input_tensor, coord, operation_attributes.cluster_axis);

    const MinimalDefaultConfig config = get_minimal_default_config(
        input_tensor,
        coord,
        forward_coord,
        backward_coord,
        output_tensor,
        operation_attributes.dim,
        num_links,
        ring_size,
        ring_index,
        topology,
        operation_attributes.sub_device_id,
        operation_attributes.num_workers_per_link,
        CoreCoord(0, 0),
        operation_attributes.reverse_order,
        operation_attributes.sub_core_grid);
    auto* mesh_device = input_tensor.device();
    const uint32_t num_workers = config.num_workers_per_direction;
    const uint32_t num_mux_cores = config.num_mux_cores_per_direction_per_link;
    const bool use_mux = num_mux_cores > 0;
    // idx_in_dir: the direction's mux first, if any, then its workers.
    auto core_at = [&](uint32_t link, uint32_t dir, uint32_t idx_in_dir) -> const CoreCoord& {
        return config
            .all_cores[(link * config.num_cores_per_link) + (dir * (num_mux_cores + num_workers)) + idx_in_dir];
    };

    const KernelSpec::CompileTimeArgs compile_args = {
        {"ring_size", ring_size},
        {"my_chip_id", ring_index},
        {"num_tiles_to_write_per_packet", config.num_tiles_to_write_per_packet},
        {"page_size", config.page_size},
        {"num_targets_forward_direction", config.num_targets_forward},
        {"num_targets_backward_direction", config.num_targets_backward},
        {"topology", static_cast<uint32_t>(topology)},
        {"gather_dim", config.normalized_dim},
        {"input_batch_head_count", config.batch_head_size},  // product of the first two dims
        {"input_tensor_Wt", config.input_tensor_Wt},
        {"input_tensor_C", config.input_tensor_C},
        {"output_tensor_Wt", config.output_tensor_Wt},
        {"output_tensor_C", config.output_tensor_C},
        {"reverse_order", static_cast<uint32_t>(operation_attributes.reverse_order)},
    };

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/"
            "minimal_default_reader_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = SEMAPHORE_0, .accessor_name = "semaphore_0"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = SEMAPHORE_1, .accessor_name = "semaphore_1"},
            },
        .compile_time_args = compile_args,
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"direction", "global_worker_id"},
                .common_runtime_arg_names = {"input_tensor_Ht", "global_worker_count", "chunks_per_sync"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    auto to_vector = [](const auto& route) { return std::vector<uint32_t>(route.begin(), route.end()); };
    // The writers differ only in their direction's semaphore and their fabric binding.
    KernelSpec writer_kernel{
        .unique_id = tt::tt_metal::KernelSpecName{"writer"},
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/"
            "minimal_default_writer_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = compile_args,
        .compile_time_array_args =
            {
                {"forward_unicast_route", to_vector(config.unicast_forward_args)},
                {"forward_barrier_route", to_vector(config.barrier_mcast_forward_args)},
                {"backward_unicast_route", to_vector(config.unicast_backward_args)},
                {"backward_barrier_route", to_vector(config.barrier_mcast_backward_args)},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"out_ready_sem_noc0_x",
                     "out_ready_sem_noc0_y",
                     "opposite_core_sem_noc0_x",
                     "opposite_core_sem_noc0_y",
                     "global_worker_id"},
                .common_runtime_arg_names = {"input_tensor_Ht", "direction", "global_worker_count", "chunks_per_sync"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer_kernel.compile_time_args.emplace("barrier_target_count", config.barrier_target_count);

    // Neither the row count nor the row alignment is in the program hash (hash_spec_without_rows).
    const tt::tt_metal::TensorSpecRelaxations rows_vary{
        .dynamic_tensor_shape = true, .relax_tensor_layout_alignment = true, .match_page_size = true};
    tt::tt_metal::ProgramSpec spec{
        .name = "all_gather_async_default",
        .dataflow_buffers =
            {
                tt::tt_metal::DataflowBufferSpec{
                    .unique_id = IN0,
                    .entry_size = config.page_size,
                    .num_entries = config.cb_num_pages,
                    .data_format_metadata = config.data_format,
                },
            },
        .tensor_parameters =
            {
                TensorParameter{
                    .unique_id = INPUT, .spec = input_tensor.mesh_tensor().tensor_spec(), .relaxations = rows_vary},
                TensorParameter{
                    .unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec(), .relaxations = rows_vary},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = SEMAPHORE_0},
                GlobalSemaphoreParameter{.unique_id = SEMAPHORE_1},
            },
    };
    if (uses_barrier_semaphore(operation_attributes)) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = BARRIER});
        writer_kernel.global_semaphore_bindings.push_back(
            GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier"});
        writer_kernel.compiler_options.defines.emplace("USE_BARRIER_SEM", "1");
    }

    // The workers derive their tile ranges on device from the common row count (all_gather_worker_split.hpp); a pinned
    // chunks_per_sync passes through, 0 means derive.
    const uint32_t global_worker_count = num_links * num_workers;
    const uint32_t chunks_per_sync = operation_attributes.chunks_per_sync.value_or(0);
    // FabricMuxConfig, which this mux came from, took 0 buffers as 8.
    const auto requested_buffers = static_cast<uint8_t>(operation_attributes.num_buffers_per_channel.value_or(1));
    const uint8_t num_buffers_per_client = requested_buffers == 0 ? uint8_t{8} : requested_buffers;
    const auto src_node = mesh_device->get_fabric_node_id(coord);

    auto run_args = per_call_run_args(operation_attributes, input_tensor, output_tensor);
    auto& reader_run_args = run_args.kernel_run_args.front();
    reader_run_args.common_runtime_arg_values.emplace("global_worker_count", global_worker_count);
    reader_run_args.common_runtime_arg_values.emplace("chunks_per_sync", chunks_per_sync);
    for (uint32_t link = 0; link < num_links; ++link) {
        for (uint32_t dir = 0; dir < num_directions_per_link; ++dir) {
            KernelSpec writer = writer_kernel;
            writer.unique_id = writer_name(link, dir);
            writer.global_semaphore_bindings.push_back(GlobalSemaphoreBinding{
                .global_semaphore_parameter_name = dir == 0 ? SEMAPHORE_0 : SEMAPHORE_1, .accessor_name = "out_ready"});

            // A direction with no neighbor binds no fabric; its writer only writes the local slice.
            const auto& neighbor = dir == 0 ? forward_coord : backward_coord;
            if (neighbor.has_value() && use_mux) {
                const tt::tt_metal::experimental::FabricMuxSpecName mux{fmt::format("mux_link{}_dir{}", link, dir)};
                spec.advanced_options.fabric_muxes.push_back(tt::tt_metal::experimental::FabricMuxSpec{
                    .unique_id = mux,
                    .node = core_at(link, dir, 0),
                    .target = ttnn::operations::ccl::common::get_fabric_target(
                        *mesh_device, src_node, mesh_device->get_fabric_node_id(*neighbor)),
                    .link = link,
                    .num_buffers_per_client = num_buffers_per_client,
                    .version_specific_config = tt::tt_metal::experimental::FabricMuxSpecV1Config{
                        .noc = tt::tt_metal::NOC::RISCV_0_default,
                        .termination_master = {
                            .kernel = writer.unique_id, .node = core_at(link, dir, num_mux_cores)}}});
                writer.advanced_options.fabric_mux_bindings.push_back(
                    tt::tt_metal::experimental::FabricMuxBinding{.fabric_mux_spec_name = mux, .accessor_name = "mux"});
                writer.compiler_options.defines.emplace("USE_WORKER_MUX", "1");
            } else if (neighbor.has_value()) {
                const tt::tt_metal::experimental::FabricConnectionsSpecName router{
                    fmt::format("router_link{}_dir{}", link, dir)};
                spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
                    .unique_id = router,
                    .targets = ttnn::operations::ccl::common::get_fabric_targets(
                        *mesh_device, src_node, {mesh_device->get_fabric_node_id(*neighbor)}),
                    .links = {{core_at(link, dir, 0), link}},
                });
                writer.advanced_options.fabric_connection_bindings.push_back(
                    tt::tt_metal::experimental::FabricConnectionBinding{
                        .fabric_connections_spec_name = router, .accessor_name = dir == 0 ? "forward" : "backward"});
            }

            auto& writer_run_args = run_args.kernel_run_args[1 + (link * num_directions_per_link) + dir];
            writer_run_args.common_runtime_arg_values.emplace("direction", dir);
            writer_run_args.common_runtime_arg_values.emplace("global_worker_count", global_worker_count);
            writer_run_args.common_runtime_arg_values.emplace("chunks_per_sync", chunks_per_sync);
            std::set<CoreRange> worker_cores;
            for (uint32_t worker = 0; worker < num_workers; ++worker) {
                const CoreCoord& core = core_at(link, dir, num_mux_cores + worker);
                const CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
                const CoreCoord opposite_core =
                    mesh_device->worker_core_from_logical_core(core_at(link, 1 - dir, num_mux_cores + worker));
                const uint32_t global_worker_id = (link * num_workers) + worker;
                worker_cores.emplace(core);
                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {{"direction", dir}, {"global_worker_id", global_worker_id}});
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {
                        {"out_ready_sem_noc0_x", static_cast<uint32_t>(virtual_core.x)},
                        {"out_ready_sem_noc0_y", static_cast<uint32_t>(virtual_core.y)},
                        {"opposite_core_sem_noc0_x", static_cast<uint32_t>(opposite_core.x)},
                        {"opposite_core_sem_noc0_y", static_cast<uint32_t>(opposite_core.y)},
                        {"global_worker_id", global_worker_id},
                    });
            }
            spec.work_units.push_back(tt::tt_metal::WorkUnitSpec{
                .name = fmt::format("link{}_dir{}", link, dir),
                .kernels = {READER, writer.unique_id},
                .target_nodes = CoreRangeSet(worker_cores),
            });
            spec.kernels.push_back(std::move(writer));
        }
    }
    spec.kernels.push_back(std::move(reader_kernel));

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts DefaultMeshWorkloadFactory::create_mesh_workload_artifacts(
    const AllGatherAsyncParams& operation_attributes,
    const AllGatherAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(
            build_default_program_at(operation_attributes, coord, tensor_args.input_tensor, output_tensor));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs DefaultMeshWorkloadFactory::override_runtime_arguments(
    const AllGatherAsyncParams& operation_attributes,
    const AllGatherAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return per_call_run_args(operation_attributes, tensor_args.input_tensor, output_tensor);
}

}  // namespace experimental::prim

}  // namespace ttnn
