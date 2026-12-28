// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "all_to_all_async_generic_program_factory.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/ccl/common/types/fabric_directions.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/per_device_run_args.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <internal/mesh_device.hpp>
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <set>
#include <unordered_set>

namespace ttnn::experimental::prim {

namespace {
ttnn::Shape get_tiled_shape(const ttnn::Tensor& input_tensor) {
    const auto& tile_shape = input_tensor.tensor_spec().tile().get_tile_shape();
    const auto& shape = input_tensor.padded_shape();
    ttsl::SmallVector<uint32_t> tiled_shape;
    tiled_shape.reserve(shape.rank());
    for (int i = 0; i < shape.rank(); i++) {
        uint32_t dim = 0;
        if (i == shape.rank() - 1) {
            dim = shape[i] / tile_shape[1];
        } else if (i == shape.rank() - 2) {
            dim = shape[i] / tile_shape[0];
        } else {
            dim = shape[i];
        }
        tiled_shape.push_back(dim);
    }
    return ttnn::Shape(tiled_shape);
}

constexpr uint32_t banks_owned_by_link(uint32_t num_dram_banks, uint32_t num_links, uint32_t link) {
    if (link >= num_dram_banks) {
        return 0;
    }
    return 1 + (num_dram_banks - 1 - link) / num_links;
}

static_assert(
    banks_owned_by_link(8, 3, 0) == 3 && banks_owned_by_link(8, 3, 1) == 3 && banks_owned_by_link(8, 3, 2) == 2,
    "Uneven 8-bank/3-link ownership must distribute as 3, 3, 2");

constexpr uint32_t direction_schedule_cores_per_link(uint32_t workers_per_direction, uint32_t num_direction_groups) {
    const uint32_t mux_cores = workers_per_direction > 1 ? num_direction_groups : 0;
    return num_direction_groups * workers_per_direction + mux_cores + 1;  // remote groups, muxes, and local copy
}

constexpr uint32_t num_cardinal_fabric_directions = ttnn::operations::ccl::common::num_fabric_directions;

struct AllToAllStreamSchedule {
    std::vector<std::vector<int32_t>> device_offsets;
    std::vector<std::vector<std::vector<uint32_t>>> block_starts;
    std::vector<std::vector<std::vector<uint32_t>>> block_ends;
    std::vector<std::vector<std::vector<uint32_t>>> block_strides;
    std::vector<std::vector<std::vector<uint32_t>>> completion_flags;
    uint32_t semaphore_sent = 0;
};

AllToAllStreamSchedule build_stream_schedule(
    const AllToAllAsyncGenericParams& operation_attributes,
    uint32_t num_links,
    const Tensor& input_tensor,
    const MeshCoordinate& mesh_coordinate,
    const tt::tt_fabric::FabricNodeId& sender_device_fabric_node_id,
    ttnn::ccl::Topology effective_topology,
    uint32_t device_index,
    bool is_ring,
    bool is_fabric_2d,
    bool split_antipode_across_arcs,
    bool use_direction_owned_schedule,
    bool use_bank_owned_schedule,
    uint32_t workers_per_direction,
    size_t num_senders_per_link,
    size_t local_sender_stream,
    uint32_t num_direction_groups,
    const std::vector<uint32_t>& direction_group_to_physical_direction,
    const std::array<int32_t, num_cardinal_fabric_directions>& physical_direction_to_group,
    uint32_t num_dram_banks,
    uint32_t blocks_per_core,
    uint32_t num_blocks,
    uint32_t block_stride) {
    AllToAllStreamSchedule schedule{
        .device_offsets = std::vector<std::vector<int32_t>>(num_senders_per_link),
        .block_starts = std::vector<std::vector<std::vector<uint32_t>>>(num_senders_per_link),
        .block_ends = std::vector<std::vector<std::vector<uint32_t>>>(num_senders_per_link),
        .block_strides = std::vector<std::vector<std::vector<uint32_t>>>(num_senders_per_link),
        .completion_flags = std::vector<std::vector<std::vector<uint32_t>>>(num_senders_per_link),
    };
    for (size_t stream = 0; stream < num_senders_per_link; ++stream) {
        schedule.block_starts[stream].resize(num_links);
        schedule.block_ends[stream].resize(num_links);
        schedule.block_strides[stream].resize(num_links);
        schedule.completion_flags[stream].resize(num_links);
    }

    auto* device = input_tensor.device();
    std::vector<std::vector<uint32_t>> destination_groups(num_senders_per_link);
    std::vector<int32_t> ring_ordered_offsets;
    std::vector<uint32_t> direction_target_indices(num_direction_groups, 0);
    auto direction_group_for_offset = [&](int32_t device_offset) -> uint32_t {
        if (!is_fabric_2d) {
            return device_offset < 0 ? 1 : 0;
        }
        const bool antipodal =
            split_antipode_across_arcs && std::abs(device_offset) * 2 == operation_attributes.num_devices;
        const int32_t route_offset = antipodal ? (device_offset > 0 ? 1 : -1) : device_offset;
        const auto connection_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, mesh_coordinate, route_offset, effective_topology, operation_attributes.cluster_axis);
        TT_FATAL(connection_coord.has_value(), "No all-to-all target at device offset {}", device_offset);
        const auto connection_node = device->get_fabric_node_id(*connection_coord);
        const auto direction =
            tt::tt_fabric::get_eth_forwarding_direction(*device, sender_device_fabric_node_id, connection_node);
        TT_FATAL(
            direction.has_value(),
            "No Fabric2D forwarding direction from all-to-all source {} to target {}",
            sender_device_fabric_node_id,
            connection_node);
        const uint32_t direction_index = static_cast<uint32_t>(*direction);
        TT_FATAL(
            direction_index < physical_direction_to_group.size() && physical_direction_to_group[direction_index] >= 0,
            "Fabric2D direction {} is absent from the collective all-to-all schedule",
            direction_index);
        return static_cast<uint32_t>(physical_direction_to_group[direction_index]);
    };
    auto sender_stream_for_offset = [&](int32_t device_offset) {
        if (device_offset == 0 && num_senders_per_link > 1) {
            return local_sender_stream;
        }
        if (use_direction_owned_schedule) {
            const uint32_t direction_group = direction_group_for_offset(device_offset);
            return static_cast<size_t>(direction_group) * workers_per_direction +
                   (direction_target_indices[direction_group]++ % workers_per_direction);
        }
        return size_t{0};
    };
    if (is_ring) {
        // Visit global destinations in the same order on every source to avoid a cyclic fabric schedule.
        // Use the shortest signed Ring offset; preserve the raw sign for an even-size antipode.
        for (uint32_t target_device = 0; target_device < operation_attributes.num_devices; ++target_device) {
            int32_t device_offset = static_cast<int32_t>(target_device) - static_cast<int32_t>(device_index);
            const int32_t half_ring = static_cast<int32_t>(operation_attributes.num_devices / 2);
            if (device_offset < -half_ring) {
                device_offset += operation_attributes.num_devices;
            } else if (device_offset > half_ring) {
                device_offset -= operation_attributes.num_devices;
            }
            if (use_direction_owned_schedule && use_bank_owned_schedule) {
                ring_ordered_offsets.push_back(device_offset);
            } else {
                const size_t sender_stream = sender_stream_for_offset(device_offset);
                schedule.device_offsets[sender_stream].push_back(device_offset);
                destination_groups[sender_stream].push_back(target_device);
            }
        }
    } else {
        // Keep a common global order on every source, but alternate destinations from opposite ends of the line.
        // This gives the independent positive/negative fabric connections a chance to drain concurrently instead
        // of issuing every destination on one side before turning to the other side.
        for (uint32_t step = 0; step < operation_attributes.num_devices; ++step) {
            const uint32_t target_device = step % 2 == 0 ? step / 2 : operation_attributes.num_devices - 1 - step / 2;
            const int32_t device_offset = static_cast<int32_t>(target_device) - static_cast<int32_t>(device_index);
            const size_t sender_stream = sender_stream_for_offset(device_offset);
            schedule.device_offsets[sender_stream].push_back(device_offset);
            destination_groups[sender_stream].push_back(step / 2);
        }
    }

    std::vector<std::vector<uint32_t>> bank_indices(num_senders_per_link);
    if (use_bank_owned_schedule) {
        const uint32_t max_banks_per_link = banks_owned_by_link(num_dram_banks, num_links, 0);
        if (is_ring && use_direction_owned_schedule) {
            // A TP4 Ring has only one or two remote destinations per direction. Assigning a whole destination to one
            // worker would leave most mux clients idle, so stripe each destination's DRAM banks across all workers in
            // that direction. Each bank still owns a full contiguous packet stream; opposite directions retain
            // opposite bank order to reduce receiver-side bank contention.
            for (uint32_t target_index = 0; target_index < ring_ordered_offsets.size(); ++target_index) {
                const int32_t device_offset = ring_ordered_offsets[target_index];
                const bool local = device_offset == 0;
                const bool antipodal = !local && split_antipode_across_arcs &&
                                       std::abs(device_offset) * 2 == operation_attributes.num_devices;
                const int32_t half_ring = static_cast<int32_t>(operation_attributes.num_devices / 2);
                for (uint32_t bank_phase = 0; bank_phase < max_banks_per_link; ++bank_phase) {
                    // Split an even Ring's antipodal destination evenly across both arcs. Source parity swaps which
                    // arc owns bank 0 so adjacent sources do not start on the same direction. Other negative routes
                    // retain reverse bank order to avoid matching the positive direction's receiver-bank phase.
                    const int32_t routed_offset =
                        antipodal ? (((bank_phase + device_index) % 2 == 0) ? half_ring : -half_ring) : device_offset;
                    const uint32_t direction_base =
                        local ? 0 : direction_group_for_offset(routed_offset) * workers_per_direction;
                    const uint32_t bank_in_link =
                        !antipodal && routed_offset < 0 ? max_banks_per_link - 1 - bank_phase : bank_phase;
                    const size_t sender_stream =
                        local ? local_sender_stream
                              : direction_base + ((bank_phase + target_index) % workers_per_direction);
                    schedule.device_offsets[sender_stream].push_back(routed_offset);
                    bank_indices[sender_stream].push_back(bank_in_link);
                }
            }
        } else {
            for (uint32_t stream = 0; stream < num_senders_per_link; ++stream) {
                auto& stream_offsets = schedule.device_offsets[stream];
                const auto ordered_targets = stream_offsets;
                const auto& ordered_groups = destination_groups[stream];
                stream_offsets.clear();
                stream_offsets.reserve(ordered_targets.size() * max_banks_per_link);
                bank_indices[stream].reserve(ordered_targets.size() * max_banks_per_link);
                // Alternate the two globally paired destinations after each bank slice. This preserves the common
                // destination order while reducing the interval during which only one fabric direction is issued.
                const uint32_t num_destination_groups =
                    is_ring ? operation_attributes.num_devices : (operation_attributes.num_devices + 1) / 2;
                for (uint32_t group = 0; group < num_destination_groups; ++group) {
                    for (uint32_t bank_phase = 0; bank_phase < max_banks_per_link; ++bank_phase) {
                        bool negative_direction_stream = false;
                        if (use_direction_owned_schedule && stream < local_sender_stream) {
                            const uint32_t direction_group = stream / workers_per_direction;
                            const uint32_t direction = direction_group_to_physical_direction[direction_group];
                            negative_direction_stream = is_fabric_2d
                                                            ? direction == tt::tt_fabric::eth_chan_directions::WEST ||
                                                                  direction == tt::tt_fabric::eth_chan_directions::NORTH
                                                            : direction_group == 1;
                        }
                        // Walk opposite directions in opposite bank orders. This preserves each same-bank contiguous
                        // packet and avoids making both directions contend for the same bank at the same time.
                        const uint32_t bank_in_link =
                            negative_direction_stream ? max_banks_per_link - 1 - bank_phase : bank_phase;
                        for (uint32_t target_index = 0; target_index < ordered_targets.size(); ++target_index) {
                            if (ordered_groups[target_index] == group) {
                                stream_offsets.push_back(ordered_targets[target_index]);
                                bank_indices[stream].push_back(bank_in_link);
                            }
                        }
                    }
                }
            }
        }
    }

    for (uint32_t link = 0; link < num_links; ++link) {
        uint32_t current_start_block = link * blocks_per_core;
        uint32_t current_end_block = (link + 1) * blocks_per_core;
        if (link == num_links - 1) {
            current_end_block = num_blocks;
        }
        for (size_t stream = 0; stream < num_senders_per_link; ++stream) {
            for (size_t schedule_index = 0; schedule_index < schedule.device_offsets[stream].size(); ++schedule_index) {
                if (use_bank_owned_schedule) {
                    const uint32_t bank_in_link = bank_indices[stream][schedule_index];
                    const uint32_t bank_start = bank_in_link * num_links + link;
                    // The final bank phase can be absent on some links when bank count is not divisible by link
                    // count. Keep the common stream schedule and represent that link's missing bank as empty work.
                    const bool link_owns_bank = bank_in_link < banks_owned_by_link(num_dram_banks, num_links, link);
                    schedule.block_starts[stream][link].push_back(link_owns_bank ? bank_start : num_blocks);
                    schedule.block_ends[stream][link].push_back(num_blocks);
                } else {
                    schedule.block_starts[stream][link].push_back(current_start_block);
                    schedule.block_ends[stream][link].push_back(current_end_block);
                }
                schedule.completion_flags[stream][link].push_back(false);
                schedule.block_strides[stream][link].push_back(block_stride);
            }
        }
    }

    // Direction-owned schedules signal at the end of each contiguous non-empty destination run. Bank-phased
    // schedules can alternate two destinations within a phase and signal once per destination and link. Both rules
    // skip absent bank phases and generic empty work ranges.
    // Each device must send the same number of completion signals that its transpose peer schedule sends back;
    // the final barrier relies on this symmetric per-pair completion-count invariant.
    for (size_t stream = 0; stream < num_senders_per_link; ++stream) {
        for (uint32_t link = 0; link < num_links; ++link) {
            std::unordered_set<int32_t> completed_offsets;
            bool has_next_nonempty_offset = false;
            int32_t next_nonempty_offset = 0;
            for (size_t schedule_index = schedule.device_offsets[stream].size(); schedule_index-- > 0;) {
                if (schedule.block_starts[stream][link][schedule_index] >=
                    schedule.block_ends[stream][link][schedule_index]) {
                    continue;
                }
                const int32_t device_offset = schedule.device_offsets[stream][schedule_index];
                const bool target_complete = use_bank_owned_schedule && !use_direction_owned_schedule
                                                 ? completed_offsets.insert(device_offset).second
                                                 : (!has_next_nonempty_offset || device_offset != next_nonempty_offset);
                if (target_complete) {
                    schedule.completion_flags[stream][link][schedule_index] = true;
                    ++schedule.semaphore_sent;
                }
                has_next_nonempty_offset = true;
                next_nonempty_offset = device_offset;
            }
        }
    }
    return schedule;
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const AllToAllAsyncGenericParams& operation_attributes,
    const AllToAllAsyncGenericProgram::ResolvedRouting& routing,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const AllToAllAsyncGenericInputs& tensor_args,
    Tensor& tensor_return_value,
    const tt::tt_metal::GlobalSemaphore& init_barrier_semaphore,
    const tt::tt_metal::GlobalSemaphore& final_barrier_semaphore) {
    using tt::tt_metal::AddRuntimeArgsForNode;
    using tt::tt_metal::ConsumerOf;
    using tt::tt_metal::DataflowBufferSpec;
    using tt::tt_metal::GlobalSemaphoreBinding;
    using tt::tt_metal::GlobalSemaphoreParameter;
    using tt::tt_metal::GlobalSemaphoreParamName;
    using tt::tt_metal::KernelRunArgs;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::KernelSpecName;
    using tt::tt_metal::ProducerOf;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::TensorParamName;
    using tt::tt_metal::experimental::FabricConnectionBinding;
    using tt::tt_metal::experimental::FabricConnectionsSpec;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;
    using tt::tt_metal::experimental::FabricMuxBinding;
    using tt::tt_metal::experimental::FabricMuxSpec;
    using tt::tt_metal::experimental::FabricMuxSpecName;

    const KernelSpecName READER{"reader"};
    const KernelSpecName TILIZE{"tilize"};
    const tt::tt_metal::DFBSpecName PACKET{"packet"};
    const tt::tt_metal::DFBSpecName ROWS{"rows"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const GlobalSemaphoreParamName INIT_BARRIER{"init_barrier"};
    const GlobalSemaphoreParamName FINAL_BARRIER{"final_barrier"};

    uint32_t device_index = ttnn::ccl::get_linearized_index_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, operation_attributes.cluster_axis);
    const uint32_t cluster_axis = operation_attributes.cluster_axis.value_or(0);
    const auto sender_device_fabric_node_id = tensor_args.input_tensor.device()->get_fabric_node_id(mesh_coordinate);

    const auto fabric_config = tt::tt_fabric::GetFabricConfig(*tensor_args.input_tensor.device());
    const bool is_fabric_2d = tt::tt_fabric::is_2d_fabric_config(fabric_config);
    // FABRIC_2D_TORUS_X/Y wraps only one mesh axis even though get_fabric_topology() reports Torus for both.
    // Resolve wrapping for the collective's axis so a Ring on the other axis cannot open a nonexistent hop.
    const bool fabric_has_wrap_links = routing.axis_topology == tt::tt_fabric::Topology::Ring;
    const bool operation_uses_wrap_links = routing.topology == ttnn::ccl::Topology::Ring && fabric_has_wrap_links;
    const auto effective_topology = routing.topology == ttnn::ccl::Topology::Ring && !operation_uses_wrap_links
                                        ? ttnn::ccl::Topology::Linear
                                        : routing.topology;
    const auto connection_topology =
        operation_uses_wrap_links ? tt::tt_fabric::Topology::Ring : tt::tt_fabric::Topology::Linear;
    const std::optional<MeshCoordinate> forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, 1, effective_topology, operation_attributes.cluster_axis);
    const std::optional<MeshCoordinate> backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, -1, effective_topology, operation_attributes.cluster_axis);
    const auto fabric_directions = ttnn::operations::ccl::common::get_neighbors(
                                       tensor_args.input_tensor.device()->get_view(),
                                       mesh_coordinate,
                                       connection_topology,
                                       operation_attributes.cluster_axis)
                                       .second;

    TT_FATAL(device_index < operation_attributes.num_devices, "DEBUG: device_index: {}", device_index);

    tt::tt_metal::ProgramSpec spec{.name = "all_to_all_async_generic"};
    MeshDevice* device = tensor_args.input_tensor.device();
    // Mesh workloads build programs for global coordinates and discard remote programs at dispatch. get_device throws
    // for remote coordinates, so only call it for local ones. A remote coordinate only needs a representative device to
    // complete construction; its translated NOC coordinates are never submitted by this rank. Local coordinates use
    // their own chip for harvesting-aware NOC translation.
    tt::tt_metal::IDevice* coordinate_device = device->is_local(mesh_coordinate)
                                                   ? tt::tt_metal::internal::get_device(*device, mesh_coordinate)
                                                   : static_cast<tt::tt_metal::IDevice*>(device);

    std::vector<Tensor> input_tensors = {tensor_args.input_tensor};
    std::vector<Tensor> output_tensors = {tensor_return_value};
    const auto& op_config = ttnn::ccl::CCLOpConfig(input_tensors, output_tensors, effective_topology);

    const auto input_shape = get_tiled_shape(tensor_args.input_tensor);
    uint32_t src_in_dims = 1;
    for (uint32_t i = operation_attributes.out_dim + 1; i < input_shape.size(); ++i) {
        src_in_dims *= input_shape[i];
    }
    const auto output_shape = get_tiled_shape(tensor_return_value);
    uint32_t dst_out_dims = 1;
    uint32_t dst_in_dims = 1;
    for (uint32_t i = 0; i < operation_attributes.in_dim; ++i) {
        dst_out_dims *= output_shape[i];
    }
    const uint32_t reader_has_extra_half_tile =
        operation_attributes.out_dim == input_shape.size() - 2 &&
        tensor_return_value.logical_shape()[operation_attributes.out_dim] % 32 == 16;
    const uint32_t writer_has_extra_half_tile =
        operation_attributes.in_dim == input_shape.size() - 2 &&
        tensor_args.input_tensor.logical_shape()[operation_attributes.in_dim] % 32 == 16;
    for (uint32_t i = operation_attributes.in_dim + 1; i < output_shape.size(); ++i) {
        dst_in_dims *= output_shape[i];
    }
    const uint32_t concat_num_half_tiles =
        output_shape[operation_attributes.in_dim] * 2 / operation_attributes.num_devices;
    const uint32_t concat_num_tiles = (concat_num_half_tiles + 1) / 2;
    const uint32_t num_blocks = dst_out_dims * dst_in_dims * concat_num_tiles;

    const bool is_ring = effective_topology == ttnn::ccl::Topology::Ring;
    const auto sub_device_id = operation_attributes.sub_device_id.value_or(device->get_sub_device_ids().at(0));
    const auto available_worker_cores =
        device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id).num_cores();
    // A row-major input is tilized on the way: its row pages are fetched, and packets carry the output's tiles.
    const bool tilize_input = tensor_args.input_tensor.layout() == Layout::ROW_MAJOR;
    const uint32_t page_size = tilize_input ? tensor_return_value.mesh_buffer().page_size() : op_config.get_page_size();
    // The row-major input's geometry (used only with tilize_input): tiles per tile row, and bytes per input row.
    const uint32_t tiles_per_row = input_shape[input_shape.size() - 1];
    const uint32_t row_bytes = tensor_args.input_tensor.mesh_buffer().page_size();
    // Tile rows buffered between the reader, the tilize kernel and the writer, so each can work while the next waits.
    constexpr uint32_t buffered_tile_rows = 2;
    const uint32_t max_payload_size = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    const uint32_t payload_capacity_pages = max_payload_size / page_size;
    const uint32_t num_dram_banks = device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    // With more than four pages, assign each stream whole destination DRAM banks. Output pages separated by the
    // bank count are physically contiguous within a bank, so the receiver can coalesce a full fabric payload even
    // though a scatter header can encode only four independent destination runs. Source pages are individually
    // address-generated, so this schedule is equally valid for DRAM and L1 inputs; that also lets the L1-input
    // perf proxy isolate reader DRAM work without silently switching to a different worker/fabric program. Keep
    // the generic scatter schedule for small payloads and non-DRAM outputs. Link l owns banks
    // l, l + num_links, ...; this remains valid when bank count is not divisible by link count.
    // A row-major input stays on the generic schedule: its tilize kernel converts whole tile rows in order.
    const bool use_bank_owned_schedule =
        !tilize_input && payload_capacity_pages > 4 &&
        tensor_return_value.memory_config().buffer_type() == BufferType::DRAM &&
        tensor_return_value.mesh_buffer().device_local_config().sharding_args.buffer_layout() ==
            TensorMemoryLayout::INTERLEAVED &&
        num_dram_banks > 0 && num_blocks >= num_dram_banks;
    const uint32_t number_pages_per_packet =
        use_bank_owned_schedule ? payload_capacity_pages : std::min<uint32_t>(4, payload_capacity_pages);
    const uint32_t block_stride = use_bank_owned_schedule ? num_dram_banks : 1;

    // Direction ownership, worker parallelism, and bank ownership are independent choices. Large messages use up to
    // three workers per physical egress; two or one are selected when a restricted subdevice cannot fit the preferred
    // schedule. Multiple workers sharing an egress use one mux, while a one-worker egress connects directly.
    constexpr uint32_t preferred_workers_per_direction = 3;
    constexpr uint32_t logical_num_directions = 2;

    // Build one collective-wide, compact ordering of the physical first-hop directions used by Fabric2D. Every chip
    // uses the same stream-group indices, even when a direction is inactive on that chip, so transpose peers retain
    // symmetric completion counts. A folded logical axis can use three or four physical egresses across the collective;
    // grouping by the actual first hop lets those paths retain the parallel mux schedule instead of falling back to the
    // serial routed schedule. Fabric1D uses fixed positive/negative logical groups.
    std::array<bool, num_cardinal_fabric_directions> collective_physical_directions{};
    if (is_fabric_2d) {
        auto record_physical_direction = [&](const MeshCoordinate& source_coord, int32_t offset) {
            const auto source_node = device->get_fabric_node_id(source_coord);
            const auto connection_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
                tensor_args.input_tensor, source_coord, offset, effective_topology, operation_attributes.cluster_axis);
            TT_FATAL(connection_coord.has_value(), "No all-to-all target at device offset {}", offset);
            const auto connection_node = device->get_fabric_node_id(*connection_coord);
            const auto direction = tt::tt_fabric::get_eth_forwarding_direction(*device, source_node, connection_node);
            TT_FATAL(
                direction.has_value(),
                "No Fabric2D forwarding direction from all-to-all source {} to target {}",
                source_node,
                connection_node);
            const uint32_t direction_index = static_cast<uint32_t>(*direction);
            TT_FATAL(
                direction_index < num_cardinal_fabric_directions,
                "All-to-all does not support Fabric2D egress direction {}",
                direction_index);
            collective_physical_directions[direction_index] = true;
        };

        for (uint32_t source_device = 0; source_device < operation_attributes.num_devices; ++source_device) {
            MeshCoordinate source_coord = mesh_coordinate;
            source_coord[cluster_axis] = source_device;
            for (uint32_t target_device = 0; target_device < operation_attributes.num_devices; ++target_device) {
                int32_t device_offset = static_cast<int32_t>(target_device) - static_cast<int32_t>(source_device);
                if (is_ring) {
                    const int32_t half_ring = static_cast<int32_t>(operation_attributes.num_devices / 2);
                    if (device_offset < -half_ring) {
                        device_offset += operation_attributes.num_devices;
                    } else if (device_offset > half_ring) {
                        device_offset -= operation_attributes.num_devices;
                    }
                }
                if (device_offset == 0) {
                    continue;
                }
                record_physical_direction(source_coord, device_offset);
            }
        }
    }

    std::vector<uint32_t> direction_group_to_physical_direction;
    std::array<int32_t, num_cardinal_fabric_directions> physical_direction_to_group{};
    physical_direction_to_group.fill(-1);
    if (is_fabric_2d) {
        for (uint32_t direction = 0; direction < num_cardinal_fabric_directions; ++direction) {
            if (collective_physical_directions[direction]) {
                physical_direction_to_group[direction] =
                    static_cast<int32_t>(direction_group_to_physical_direction.size());
                direction_group_to_physical_direction.push_back(direction);
            }
        }
    } else {
        direction_group_to_physical_direction = {0, 1};
    }
    const uint32_t num_direction_groups = static_cast<uint32_t>(direction_group_to_physical_direction.size());
    TT_FATAL(num_direction_groups > 0, "All-to-all collective has no remote direction groups");
    // Fabric2D route selection and encoding are owned by Fabric. Until Fabric exposes an arc-constrained routing API,
    // send each antipodal destination through canonical unicast routing instead of constructing a route in TTNN.
    const bool split_antipode_across_arcs = is_ring && !is_fabric_2d;

    const uint32_t max_useful_workers_per_direction =
        is_ring ? preferred_workers_per_direction
                : std::min(preferred_workers_per_direction, operation_attributes.num_devices - 1);
    TT_FATAL(max_useful_workers_per_direction > 0, "Direction-owned all-to-all requires at least two devices");
    // Normalize the message into full-payload packet equivalents per direction-worker lane. A lane is the pair of
    // same-index positive/negative workers: destination placement decides which member receives the work, while the
    // total message determines whether adding that lane can amortize its worker and mux startup. Linear requires 16
    // packet equivalents per lane. Ring requires four because the compact schedule serializes both physical directions
    // through one remote stream. Unlike a byte cutoff, this scales with fabric payload capacity, tensor page size,
    // link count, and the number of useful worker lanes.
    constexpr uint32_t linear_min_packets_per_lane = 16;
    constexpr uint32_t ring_min_packets_per_lane = 4;
    const uint32_t min_packets_per_lane = is_ring ? ring_min_packets_per_lane : linear_min_packets_per_lane;
    const uint64_t packets_per_lane =
        tensor_return_value.mesh_buffer().num_pages() /
        (static_cast<uint64_t>(routing.num_links) * max_useful_workers_per_direction * number_pages_per_packet);
    // The thresholds apply to two direction groups. Folded axes can require three or four physical egresses, each with
    // its own workers and mux, so scale the startup cost proportionally.
    const bool parallel_workers_are_worthwhile =
        packets_per_lane * logical_num_directions >= static_cast<uint64_t>(min_packets_per_lane) * num_direction_groups;
    uint32_t workers_per_direction = 0;
    if (parallel_workers_are_worthwhile) {
        // Qualify the preferred three-worker schedule before adapting to core capacity. Two workers are a
        // restricted-subdevice fallback for large messages, not a lower size tier.
        for (uint32_t candidate = max_useful_workers_per_direction; candidate > 0; --candidate) {
            if (direction_schedule_cores_per_link(candidate, num_direction_groups) * routing.num_links <=
                available_worker_cores) {
                workers_per_direction = candidate;
                break;
            }
        }
    }
    // A single direct worker per direction is safe for generic scatter order. Bank-owned batches can cyclically block
    // independent direct directions, so use the compact schedule when a restricted subdevice cannot fit a mux tier.
    if (workers_per_direction == 1 && use_bank_owned_schedule) {
        workers_per_direction = 0;
    }
    const bool use_direction_owned_schedule = workers_per_direction > 0;
    const bool use_worker_mux = workers_per_direction > 1;
    const uint32_t mux_cores_per_direction = workers_per_direction + 1;
    const uint32_t direction_senders_per_link = num_direction_groups * workers_per_direction + 1;
    const uint32_t direction_total_cores_per_link =
        direction_schedule_cores_per_link(workers_per_direction, num_direction_groups);
    const size_t num_senders_per_link = use_direction_owned_schedule
                                            ? direction_senders_per_link
                                            : (available_worker_cores >= 2 * routing.num_links ? 2 : 1);
    const uint32_t total_cores_per_link =
        use_direction_owned_schedule ? direction_total_cores_per_link : num_senders_per_link;
    const auto [all_worker_core_range, all_worker_cores] = ttnn::ccl::choose_worker_cores(
        routing.num_links, total_cores_per_link, device, operation_attributes.sub_device_id);
    (void)all_worker_core_range;
    TT_FATAL(
        all_worker_cores.size() == static_cast<size_t>(routing.num_links) * total_cores_per_link,
        "All-to-all needs {} worker cores ({} links x {} cores/link), but only {} were selected",
        routing.num_links * total_cores_per_link,
        routing.num_links,
        total_cores_per_link,
        all_worker_cores.size());

    std::vector<CoreCoord> sender_worker_cores;
    sender_worker_cores.reserve(routing.num_links * num_senders_per_link);
    std::vector<std::vector<CoreCoord>> mux_cores(
        use_worker_mux ? routing.num_links : 0, std::vector<CoreCoord>(use_worker_mux ? num_direction_groups : 0));
    std::set<CoreRange> sender_worker_core_set;
    for (uint32_t link = 0; link < routing.num_links; ++link) {
        const uint32_t link_base = link * total_cores_per_link;
        if (use_worker_mux) {
            for (uint32_t direction_group = 0; direction_group < num_direction_groups; ++direction_group) {
                const uint32_t direction_base = link_base + direction_group * mux_cores_per_direction;
                mux_cores[link][direction_group] = all_worker_cores[direction_base];
                for (uint32_t worker = 0; worker < workers_per_direction; ++worker) {
                    sender_worker_cores.push_back(all_worker_cores[direction_base + 1 + worker]);
                }
            }
            sender_worker_cores.push_back(all_worker_cores[link_base + direction_total_cores_per_link - 1]);
        } else if (use_direction_owned_schedule) {
            for (uint32_t worker = 0; worker < num_direction_groups * workers_per_direction; ++worker) {
                sender_worker_cores.push_back(all_worker_cores[link_base + worker]);
            }
            sender_worker_cores.push_back(all_worker_cores[link_base + direction_total_cores_per_link - 1]);
        } else {
            for (uint32_t stream = 0; stream < num_senders_per_link; ++stream) {
                sender_worker_cores.push_back(all_worker_cores[link_base + stream]);
            }
        }
        for (uint32_t stream = 0; stream < num_senders_per_link; ++stream) {
            sender_worker_core_set.emplace(sender_worker_cores[link * num_senders_per_link + stream]);
        }
    }
    const CoreRangeSet sender_worker_core_range(sender_worker_core_set);

    // Four packet entries: the reader fills two at a time (all_to_all_sender_reader.cpp), and the even depth keeps each
    // pair contiguous, while the writer drains the other two. Depth is counted in packets, independent of payload/page
    // geometry; a one-page payload still needs multiple entries to avoid fully serializing both kernels.
    constexpr uint32_t packet_depth = 4;
    // With tilize_input the packet buffer holds one page per tile: a whole number of tile rows and of packets, at
    // least buffered_tile_rows of them (all_to_all_tilize_common.hpp).
    const uint32_t range_align_tiles = std::lcm(tiles_per_row, number_pages_per_packet);
    const uint32_t tilized_packet_tiles = tt::round_up(buffered_tile_rows * tiles_per_row, range_align_tiles);
    const tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = PACKET,
        .entry_size = tilize_input ? page_size : number_pages_per_packet * page_size,
        .num_entries = tilize_input ? tilized_packet_tiles : packet_depth,
        .data_format_metadata = data_format});
    KernelSpec::CompilerOptions::Defines tilize_defines;
    if (tilize_input) {
        TT_FATAL(
            !reader_has_extra_half_tile && !writer_has_extra_half_tile &&
                row_bytes * tt::constants::TILE_HEIGHT == tiles_per_row * page_size,
            "all_to_all_async_generic: a row-major input needs whole tiles");
        // The reader fetches one tile row of input rows while the tilize kernel converts the other.
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = ROWS,
            .entry_size = page_size,
            .num_entries = buffered_tile_rows * tiles_per_row,
            .data_format_metadata = data_format});
        tilize_defines.emplace("TILIZE_INPUT", "1");
    }

    const uint32_t num_cores_per_blocks = routing.num_links;
    // A row-major input is fetched a tile row at a time, so each link's share is whole tile rows.
    const uint32_t tile_rows_per_link = num_blocks / tiles_per_row / num_cores_per_blocks;
    const uint32_t blocks_per_core =
        tilize_input ? tile_rows_per_link * tiles_per_row : num_blocks / num_cores_per_blocks;
    const size_t local_sender_stream = num_senders_per_link - 1;

    KernelSpec sender_reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async_generic/device/kernels/"
            "all_to_all_sender_reader.cpp",
        .compiler_options = {.defines = tilize_defines},
        .dfb_bindings = {tilize_input ? ProducerOf(ROWS, "rows") : ProducerOf(PACKET, "packet")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"input_page_size", page_size},
             {"num_devices", operation_attributes.num_devices},
             {"split_dim_size", input_shape[operation_attributes.out_dim]},
             {"inner_dims_size", src_in_dims},
             {"last_dim_size", input_shape[input_shape.size() - 1]},
             {"has_reader_tail", reader_has_extra_half_tile},
             {"has_writer_tail", writer_has_extra_half_tile},
             {"concat_num_tiles", concat_num_tiles},
             {"dst_inner_dims_size", dst_in_dims},
             {"max_pages_per_packet", number_pages_per_packet}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (tilize_input) {
        sender_reader.compile_time_args.emplace("row_bytes", row_bytes);
        sender_reader.compile_time_args.emplace("tiles_per_row", tiles_per_row);
    }

    const auto stream_schedule = build_stream_schedule(
        operation_attributes,
        routing.num_links,
        tensor_args.input_tensor,
        mesh_coordinate,
        sender_device_fabric_node_id,
        effective_topology,
        device_index,
        is_ring,
        is_fabric_2d,
        split_antipode_across_arcs,
        use_direction_owned_schedule,
        use_bank_owned_schedule,
        workers_per_direction,
        num_senders_per_link,
        local_sender_stream,
        num_direction_groups,
        direction_group_to_physical_direction,
        physical_direction_to_group,
        num_dram_banks,
        blocks_per_core,
        num_blocks,
        block_stride);
    const auto& device_offsets = stream_schedule.device_offsets;
    const auto& block_starts = stream_schedule.block_starts;
    const auto& block_ends = stream_schedule.block_ends;
    const auto& block_strides = stream_schedule.block_strides;
    const auto& completion_flags = stream_schedule.completion_flags;
    const uint32_t semaphore_sent = stream_schedule.semaphore_sent;
    // Fabric2D: the compact schedule's single stream must open exactly the egresses the fabric routes this chip's
    // destinations through, because the writer selects a connection by the fabric's next hop
    // (get_next_hop_router_direction). get_neighbors() derives directions from the LOGICAL axis (axis 1 -> E/W,
    // axis 0 -> N/S), which differs from the physical first hop when the mesh view is folded relative to the fabric
    // mesh -- e.g. a LoudBox opened as 4x2, whose 2-wide axis is not the fabric's E/W -- and the writer then traps in
    // fail_stop_invalid_fabric_route(). Ask the fabric instead, as the direction-owned schedule above already does.
    uint32_t all_fabric_direction_mask = ttnn::operations::ccl::common::fabric_directions_to_mask(fabric_directions);
    if (is_fabric_2d) {
        all_fabric_direction_mask = 0;
        const auto self_node = device->get_fabric_node_id(mesh_coordinate);
        for (uint32_t target_device = 0; target_device < operation_attributes.num_devices; ++target_device) {
            int32_t device_offset = static_cast<int32_t>(target_device) - static_cast<int32_t>(device_index);
            if (is_ring) {
                const int32_t half_ring = static_cast<int32_t>(operation_attributes.num_devices / 2);
                if (device_offset < -half_ring) {
                    device_offset += operation_attributes.num_devices;
                } else if (device_offset > half_ring) {
                    device_offset -= operation_attributes.num_devices;
                }
            }
            if (device_offset == 0) {
                continue;
            }
            const auto target_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
                tensor_args.input_tensor, mesh_coordinate, device_offset, effective_topology, cluster_axis);
            TT_FATAL(target_coord.has_value(), "No all-to-all target at device offset {}", device_offset);
            const auto direction = tt::tt_fabric::get_eth_forwarding_direction(
                *device, self_node, device->get_fabric_node_id(*target_coord));
            TT_FATAL(
                direction.has_value() && static_cast<uint32_t>(*direction) < num_cardinal_fabric_directions,
                "No Fabric2D cardinal forwarding direction from all-to-all source {} to target {}",
                self_node,
                device->get_fabric_node_id(*target_coord));
            all_fabric_direction_mask |= 1U << static_cast<uint32_t>(*direction);
        }
    }
    std::vector<uint32_t> sender_stream_direction_masks(num_senders_per_link, 0);
    if (use_direction_owned_schedule) {
        // Direction indices follow {East, West, North, South}. Axis 1 is horizontal and axis 0 is vertical.
        // A 1D connection only needs distinct non-zero masks; its low-latency header routes by signed hop count.
        for (uint32_t direction_group = 0; direction_group < num_direction_groups; ++direction_group) {
            const uint32_t direction = direction_group_to_physical_direction[direction_group];
            bool has_connection = direction_group == 0 ? forward_coord.has_value() : backward_coord.has_value();
            if (is_fabric_2d) {
                has_connection = false;
                for (uint32_t worker = 0; worker < workers_per_direction && !has_connection; ++worker) {
                    const auto& offsets = device_offsets[direction_group * workers_per_direction + worker];
                    has_connection = std::any_of(
                        offsets.begin(), offsets.end(), [](int32_t device_offset) { return device_offset != 0; });
                }
            }
            if (!has_connection) {
                continue;
            }
            for (uint32_t worker = 0; worker < workers_per_direction; ++worker) {
                sender_stream_direction_masks[direction_group * workers_per_direction + worker] = 1U << direction;
            }
        }
    } else {
        sender_stream_direction_masks[0] = all_fabric_direction_mask;
    }

    struct Fabric2DConnectionInfo {
        std::optional<tt::tt_fabric::FabricNodeId> representative_node;
        std::vector<uint32_t> common_links;
    };
    auto add_fabric2d_connection_target = [&](std::array<Fabric2DConnectionInfo, num_cardinal_fabric_directions>& infos,
                                              int32_t device_offset) {
        if (device_offset == 0) {
            return;
        }
        const bool antipodal =
            split_antipode_across_arcs && std::abs(device_offset) * 2 == operation_attributes.num_devices;
        const int32_t route_offset = antipodal ? (device_offset > 0 ? 1 : -1) : device_offset;
        const auto connection_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            tensor_args.input_tensor,
            mesh_coordinate,
            route_offset,
            effective_topology,
            operation_attributes.cluster_axis);
        TT_FATAL(connection_coord.has_value(), "No all-to-all target at device offset {}", device_offset);

        const auto connection_node = device->get_fabric_node_id(*connection_coord);
        const auto direction =
            tt::tt_fabric::get_eth_forwarding_direction(*device, sender_device_fabric_node_id, connection_node);
        TT_FATAL(
            direction.has_value(),
            "No Fabric2D forwarding direction from all-to-all source {} to target {}",
            sender_device_fabric_node_id,
            connection_node);
        auto& info = infos[static_cast<uint32_t>(*direction)];
        const auto valid_links =
            tt::tt_fabric::get_forwarding_link_indices(*device, sender_device_fabric_node_id, connection_node);
        TT_FATAL(
            !valid_links.empty(),
            "No Fabric2D forwarding links from all-to-all source {} to target {}",
            sender_device_fabric_node_id,
            connection_node);
        if (!info.representative_node.has_value()) {
            info.representative_node = connection_node;
            info.common_links = valid_links;
            return;
        }
        std::erase_if(info.common_links, [&](uint32_t link) {
            return std::find(valid_links.begin(), valid_links.end(), link) == valid_links.end();
        });
        TT_FATAL(
            !info.common_links.empty(),
            "Fabric2D all-to-all targets in direction {} have no common forwarding link",
            static_cast<uint32_t>(*direction));
    };

    const CoreCoord drain_sync_logical_core = sender_worker_cores[0];
    const auto drain_sync_core = is_fabric_2d
                                     ? coordinate_device->worker_core_from_logical_core(drain_sync_logical_core)
                                     : device->worker_core_from_logical_core(drain_sync_logical_core);
    size_t drain_candidate_index = 0;
    if (is_fabric_2d) {
        const auto candidate_it = std::find(
            operation_attributes.drain_logical_core_candidates.begin(),
            operation_attributes.drain_logical_core_candidates.end(),
            drain_sync_logical_core);
        TT_FATAL(
            candidate_it != operation_attributes.drain_logical_core_candidates.end(),
            "All-to-all drain logical core {} is not one of the exchanged candidates",
            drain_sync_logical_core);
        drain_candidate_index = std::distance(operation_attributes.drain_logical_core_candidates.begin(), candidate_it);
        TT_FATAL(
            operation_attributes.drain_virtual_cores.size() ==
                device->shape().mesh_size() * operation_attributes.drain_logical_core_candidates.size(),
            "All-to-all drain-core map has {} entries for {} nodes and {} candidates",
            operation_attributes.drain_virtual_cores.size(),
            device->shape().mesh_size(),
            operation_attributes.drain_logical_core_candidates.size());
    }
    auto get_target_drain_core = [&](const MeshCoordinate& target_coord) {
        const size_t target_index =
            target_coord.to_linear_index(device->shape()) * operation_attributes.drain_logical_core_candidates.size() +
            drain_candidate_index;
        TT_FATAL(
            target_index < operation_attributes.drain_virtual_cores.size(),
            "Missing all-to-all drain core for mesh coordinate {}",
            target_coord);
        return operation_attributes.drain_virtual_cores[target_index];
    };
    bool use_multicast_initialization = is_fabric_2d && routing.axis_is_straight;
    // Physical fabric slots the multicast initialization uses toward the +1 / -1 ends of the axis. On a straight axis
    // the first hop to the adjacent chip is the whole line's direction, whatever the mesh view's orientation (a LoudBox
    // opened as 4x2 runs its 2-wide axis North/South). Only a side with chips to reach is resolved, so a Ring's wrap
    // neighbour never picks the direction. The logical defaults are what Fabric1D and unused sides carry.
    uint32_t mcast_positive_direction =
        cluster_axis == 1 ? tt::tt_fabric::eth_chan_directions::EAST : tt::tt_fabric::eth_chan_directions::SOUTH;
    uint32_t mcast_negative_direction =
        cluster_axis == 1 ? tt::tt_fabric::eth_chan_directions::WEST : tt::tt_fabric::eth_chan_directions::NORTH;
    if (use_multicast_initialization) {
        const auto self_node = device->get_fabric_node_id(mesh_coordinate);
        // Returns false (fall back to per-destination unicast initialization) when the fabric gives no cardinal
        // first hop toward the adjacent chip.
        auto resolve_line_direction = [&](int32_t offset, uint32_t& slot) {
            const auto neighbor = ttnn::ccl::get_physical_neighbor_from_physical_coord(
                tensor_args.input_tensor, mesh_coordinate, offset, ttnn::ccl::Topology::Linear, cluster_axis);
            if (!neighbor.has_value()) {
                return false;
            }
            const auto direction =
                tt::tt_fabric::get_eth_forwarding_direction(*device, self_node, device->get_fabric_node_id(*neighbor));
            if (!direction.has_value() || static_cast<uint32_t>(*direction) >= num_cardinal_fabric_directions) {
                return false;
            }
            slot = static_cast<uint32_t>(*direction);
            return true;
        };
        if (device_index + 1 < operation_attributes.num_devices) {
            use_multicast_initialization = resolve_line_direction(1, mcast_positive_direction);
        }
        if (use_multicast_initialization && device_index > 0) {
            use_multicast_initialization = resolve_line_direction(-1, mcast_negative_direction);
        }
    }
    if (use_multicast_initialization) {
        // Multicast is valid only on a physically straight axis and when every destination maps the drain semaphore
        // to the same harvested worker. Bent axes and heterogeneous harvesting use destination-specific unicasts.
        for (uint32_t target_device = 0;
             target_device < operation_attributes.num_devices && use_multicast_initialization;
             ++target_device) {
            MeshCoordinate target_coord = mesh_coordinate;
            target_coord[cluster_axis] = target_device;
            use_multicast_initialization = get_target_drain_core(target_coord) == drain_sync_core;
        }
    }

    // One writer KernelSpec per set of cores that share fabric bindings, over the same source.
    std::vector<KernelSpec> sender_writers;
    std::vector<std::vector<uint32_t>> sender_writer_core_ids;
    auto add_sender_writer = [&](std::string name, uint32_t direction_mask, std::vector<uint32_t> core_ids) {
        KernelSpec sender_writer{
            .unique_id = KernelSpecName{std::move(name)},
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async_generic/device/kernels/"
                "all_to_all_sender_writer.cpp",
            .compiler_options = {.defines = tilize_defines},
            .dfb_bindings = {ConsumerOf(PACKET, "packet")},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
            .global_semaphore_bindings =
                {GlobalSemaphoreBinding{
                     .global_semaphore_parameter_name = INIT_BARRIER, .accessor_name = "init_barrier"},
                 GlobalSemaphoreBinding{
                     .global_semaphore_parameter_name = FINAL_BARRIER, .accessor_name = "final_barrier"}},
            .compile_time_args =
                {{"num_devices", operation_attributes.num_devices},
                 {"concat_dim_size", output_shape[operation_attributes.in_dim]},
                 {"inner_dims_size", dst_in_dims},
                 {"has_half_tile", writer_has_extra_half_tile},
                 {"output_page_size", page_size},
                 {"semaphore_expected_value", semaphore_sent},
                 {"concat_num_tiles", concat_num_tiles},
                 {"topology", static_cast<uint32_t>(effective_topology)},
                 {"replicate_axis", cluster_axis},
                 {"source_mesh_id", *sender_device_fabric_node_id.mesh_id},
                 {"is_fabric_2d", is_fabric_2d},
                 {"fabric_direction_mask", direction_mask},
                 {"max_pages_per_packet", number_pages_per_packet},
                 {"use_multicast_initialization", use_multicast_initialization},
                 {"mcast_positive_direction", mcast_positive_direction},
                 {"mcast_negative_direction", mcast_negative_direction},
                 {"mux_num_clients", workers_per_direction}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };
        if (tilize_input) {
            sender_writer.compile_time_args.emplace("range_align_tiles", range_align_tiles);
        }
        sender_writers.push_back(std::move(sender_writer));
        sender_writer_core_ids.push_back(std::move(core_ids));
    };

    if (use_worker_mux) {
        constexpr uint8_t num_mux_buffers_per_channel = 2;
        // One mux per active (link, direction group).
        for (uint32_t link = 0; link < routing.num_links; ++link) {
            for (uint32_t direction_group = 0; direction_group < num_direction_groups; ++direction_group) {
                const uint32_t representative_stream = direction_group * workers_per_direction;
                if (sender_stream_direction_masks[representative_stream] == 0) {
                    continue;
                }
                const uint32_t physical_direction = direction_group_to_physical_direction[direction_group];
                std::optional<tt::tt_fabric::FabricNodeId> connection_node;
                std::vector<uint32_t> common_links;
                if (is_fabric_2d) {
                    std::array<Fabric2DConnectionInfo, num_cardinal_fabric_directions> connection_infos;
                    for (uint32_t worker = 0; worker < workers_per_direction; ++worker) {
                        const auto& offsets = device_offsets[direction_group * workers_per_direction + worker];
                        for (const int32_t device_offset : offsets) {
                            add_fabric2d_connection_target(connection_infos, device_offset);
                        }
                    }
                    connection_node = connection_infos[physical_direction].representative_node;
                    common_links = std::move(connection_infos[physical_direction].common_links);
                } else {
                    const auto& neighbor_coord = direction_group == 0 ? forward_coord : backward_coord;
                    if (neighbor_coord.has_value()) {
                        connection_node = device->get_fabric_node_id(*neighbor_coord);
                    }
                }
                TT_FATAL(connection_node.has_value(), "Active all-to-all mux direction has no connection node");
                uint32_t connection_link = link;
                // Fabric1D wrap links are not represented in the routing table, so use the configured link index.
                if (is_fabric_2d) {
                    TT_FATAL(
                        link < common_links.size(),
                        "All-to-all link {} is unavailable for Fabric2D mux direction {} ({} link(s) available)",
                        link,
                        physical_direction,
                        common_links.size());
                    connection_link = common_links[link];
                }
                const FabricMuxSpecName mux_name{fmt::format("mux_l{}_d{}", link, direction_group)};
                spec.advanced_options.fabric_muxes.push_back(FabricMuxSpec{
                    .unique_id = mux_name,
                    .node = mux_cores[link][direction_group],
                    .target = ttnn::operations::ccl::common::get_fabric_target(
                        *device, sender_device_fabric_node_id, *connection_node),
                    .link = connection_link,
                    .num_buffers_per_client = num_mux_buffers_per_channel,
                    .version_specific_config = tt::tt_metal::experimental::FabricMuxSpecV2Config{}});
                std::vector<uint32_t> core_ids(workers_per_direction);
                std::iota(core_ids.begin(), core_ids.end(), (link * num_senders_per_link) + representative_stream);
                add_sender_writer(
                    fmt::format("sender_writer_l{}_d{}", link, direction_group),
                    sender_stream_direction_masks[representative_stream],
                    std::move(core_ids));
                sender_writers.back().advanced_options.fabric_mux_bindings.push_back(
                    FabricMuxBinding{.fabric_mux_spec_name = mux_name, .accessor_name = "mux"});
            }
        }
    }

    std::vector<uint32_t> unconnected_core_ids;
    for (uint32_t stream = 0; stream < num_senders_per_link; ++stream) {
        std::vector<uint32_t> core_ids;
        core_ids.reserve(routing.num_links);
        for (uint32_t link = 0; link < routing.num_links; ++link) {
            core_ids.push_back((link * num_senders_per_link) + stream);
        }
        if (sender_stream_direction_masks[stream] == 0) {
            unconnected_core_ids.insert(unconnected_core_ids.end(), core_ids.begin(), core_ids.end());
            continue;
        }
        if (use_worker_mux) {
            continue;
        }
        add_sender_writer(
            fmt::format("sender_writer_s{}", stream), sender_stream_direction_masks[stream], std::move(core_ids));
        // Connects every core of this stream to `peers`, each core on its own link.
        auto add_connections = [&](const char* accessor_name,
                                   const std::vector<tt::tt_fabric::FabricNodeId>& peers,
                                   const std::vector<uint32_t>& stream_links) {
            const FabricConnectionsSpecName connections_name{fmt::format("{}_s{}", accessor_name, stream)};
            tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> fabric_links;
            for (uint32_t link = 0; link < routing.num_links; ++link) {
                fabric_links.emplace(sender_worker_cores[(link * num_senders_per_link) + stream], stream_links[link]);
            }
            spec.advanced_options.fabric_connections.push_back(FabricConnectionsSpec{
                .unique_id = connections_name,
                .targets =
                    ttnn::operations::ccl::common::get_fabric_targets(*device, sender_device_fabric_node_id, peers),
                .links = std::move(fabric_links)});
            sender_writers.back().advanced_options.fabric_connection_bindings.push_back(FabricConnectionBinding{
                .fabric_connections_spec_name = connections_name, .accessor_name = accessor_name});
        };
        if (is_fabric_2d) {
            // One routed connection for every physical first-hop direction used by this stream, all on one link that
            // every direction can forward on. The manager tags each connection by physical direction for the kernel's
            // route lookup.
            std::array<Fabric2DConnectionInfo, num_cardinal_fabric_directions> connection_infos;
            for (const int32_t device_offset : device_offsets[stream]) {
                add_fabric2d_connection_target(connection_infos, device_offset);
            }
            std::vector<tt::tt_fabric::FabricNodeId> connection_nodes;
            std::vector<uint32_t> stream_links;
            for (const auto& info : connection_infos) {
                if (!info.representative_node.has_value()) {
                    continue;
                }
                if (connection_nodes.empty()) {
                    stream_links = info.common_links;
                } else {
                    std::erase_if(stream_links, [&](uint32_t stream_link) {
                        return std::find(info.common_links.begin(), info.common_links.end(), stream_link) ==
                               info.common_links.end();
                    });
                }
                connection_nodes.push_back(*info.representative_node);
            }
            TT_FATAL(
                routing.num_links <= stream_links.size(),
                "All-to-all needs {} links, but the Fabric2D directions of stream {} have {} common link(s)",
                routing.num_links,
                stream,
                stream_links.size());
            add_connections("routes", connection_nodes, stream_links);
        } else {
            const bool owns_positive_direction = !use_direction_owned_schedule || stream < workers_per_direction;
            const bool owns_negative_direction = !use_direction_owned_schedule || stream >= workers_per_direction;
            std::vector<uint32_t> links(routing.num_links);
            std::iota(links.begin(), links.end(), 0);
            if (owns_positive_direction && forward_coord.has_value()) {
                add_connections("forward", {device->get_fabric_node_id(*forward_coord)}, links);
            }
            if (owns_negative_direction && backward_coord.has_value()) {
                add_connections("backward", {device->get_fabric_node_id(*backward_coord)}, links);
            }
        }
    }
    if (!unconnected_core_ids.empty()) {
        add_sender_writer("sender_writer_unconnected", /*direction_mask=*/0, std::move(unconnected_core_ids));
    }

    CoreRange sender_box = sender_worker_core_range.bounding_box();
    // Swap start and end coord
    // MeshDevice translates through a representative chip, which is insufficient when Galaxy chips have different
    // Tensix harvesting maps. These addresses are consumed by the program at mesh_coordinate, so translate them on
    // that chip specifically.
    const uint32_t mcast_dest_noc_start_x = coordinate_device->worker_core_from_logical_core(sender_box.end_coord).x;
    const uint32_t mcast_dest_noc_end_x = coordinate_device->worker_core_from_logical_core(sender_box.start_coord).x;
    const uint32_t mcast_dest_noc_start_y = coordinate_device->worker_core_from_logical_core(sender_box.end_coord).y;
    const uint32_t mcast_dest_noc_end_y = coordinate_device->worker_core_from_logical_core(sender_box.start_coord).y;
    const uint32_t mcast_size = sender_box.size();

    // Array args have one length per KernelSpec: pad each core's targets to the KernelSpec's longest list.
    constexpr uint32_t reader_target_words = 4;
    const uint32_t writer_target_words = is_fabric_2d ? 9 : 7;
    auto max_num_targets = [&](const std::vector<uint32_t>& core_ids) {
        size_t max_targets = 1;
        for (const uint32_t core_id : core_ids) {
            max_targets = std::max(max_targets, device_offsets[core_id % num_senders_per_link].size());
        }
        return static_cast<uint32_t>(max_targets);
    };
    std::vector<uint32_t> all_core_ids(sender_worker_cores.size());
    std::iota(all_core_ids.begin(), all_core_ids.end(), 0);
    const uint32_t reader_max_targets = max_num_targets(all_core_ids);

    sender_reader.runtime_arg_schema = {
        .runtime_arg_names = {"num_targets"},
        .common_runtime_arg_names = {"device_index"},
        .runtime_array_args = {{.name = "targets", .size = reader_max_targets * reader_target_words}}};
    KernelRunArgs reader_run_args{.kernel = READER, .common_runtime_arg_values = {{"device_index", device_index}}};
    KernelRunArgs tilize_run_args{.kernel = TILIZE};
    for (const uint32_t core_id : all_core_ids) {
        const auto& core = sender_worker_cores[core_id];
        const size_t sender_stream = core_id % num_senders_per_link;
        const uint32_t link = core_id / num_senders_per_link;
        const auto& stream_device_offsets = device_offsets[sender_stream];
        const uint32_t num_targets = stream_device_offsets.size();
        std::vector<uint32_t> targets;
        targets.reserve(reader_max_targets * reader_target_words);
        for (uint32_t i = 0; i < num_targets; ++i) {
            targets.push_back(stream_device_offsets[i]);
            targets.push_back(block_starts[sender_stream][link][i]);
            targets.push_back(block_ends[sender_stream][link][i]);
            targets.push_back(block_strides[sender_stream][link][i]);
        }
        targets.resize(reader_max_targets * reader_target_words, 0);
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"num_targets", num_targets}});
        reader_run_args.runtime_array_arg_values["targets"][core] = targets;
        if (tilize_input) {
            // The tile rows of each of this stream's non-empty ranges, in order.
            std::vector<uint32_t> range_tile_rows;
            for (uint32_t i = 0; i < num_targets; ++i) {
                const uint32_t start = block_starts[sender_stream][link][i], end = block_ends[sender_stream][link][i];
                if (start >= end) {
                    continue;
                }
                TT_FATAL(
                    block_strides[sender_stream][link][i] == 1 && start % tiles_per_row == 0 &&
                        (end - start) % tiles_per_row == 0,
                    "all_to_all_async_generic: a row-major input needs ranges of whole {}-tile rows, got [{}, {})",
                    tiles_per_row,
                    start,
                    end);
                range_tile_rows.push_back((end - start) / tiles_per_row);
            }
            AddRuntimeArgsForNode(tilize_run_args.runtime_arg_values, core, {{"num_ranges", range_tile_rows.size()}});
            range_tile_rows.resize(reader_max_targets, 0);
            tilize_run_args.runtime_array_arg_values["range_tile_rows"][core] = range_tile_rows;
        }
    }

    tt::tt_metal::ProgramRunArgs run_args;
    spec.kernels.push_back(std::move(sender_reader));
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    if (tilize_input) {
        spec.kernels.push_back(KernelSpec{
            .unique_id = TILIZE,
            .source = "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async_generic/device/kernels/"
                      "all_to_all_tilize_compute.cpp",
            .compiler_options = {.opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
            .dfb_bindings = {ConsumerOf(ROWS, "rows"), ProducerOf(PACKET, "packet")},
            .compile_time_args = {{"tiles_per_row", tiles_per_row}, {"range_align_tiles", range_align_tiles}},
            .runtime_arg_schema =
                {.runtime_arg_names = {"num_ranges"},
                 .runtime_array_args = {{.name = "range_tile_rows", .size = reader_max_targets}}},
            .hw_config = tt::tt_metal::ComputeHardwareConfig{},
        });
        run_args.kernel_run_args.push_back(std::move(tilize_run_args));
    }

    for (size_t writer_index = 0; writer_index < sender_writers.size(); ++writer_index) {
        auto& sender_writer = sender_writers[writer_index];
        const auto& core_ids = sender_writer_core_ids[writer_index];
        const uint32_t writer_max_targets = max_num_targets(core_ids);
        sender_writer.runtime_arg_schema = {
            .runtime_arg_names = {"stream", "link", "num_targets"},
            .common_runtime_arg_names =
                {"device_index",
                 "full_block_offset",
                 "source_chip_id",
                 "mcast_dest_noc_start_x",
                 "mcast_dest_noc_start_y",
                 "mcast_dest_noc_end_x",
                 "mcast_dest_noc_end_y",
                 "mcast_size",
                 "drain_core_x",
                 "drain_core_y"},
            .runtime_array_args = {{.name = "targets", .size = writer_max_targets * writer_target_words}}};
        KernelRunArgs writer_run_args{
            .kernel = sender_writer.unique_id,
            .common_runtime_arg_values = {
                {"device_index", device_index},
                {"full_block_offset", (concat_num_half_tiles * device_index) / 2},
                {"source_chip_id", sender_device_fabric_node_id.chip_id},
                {"mcast_dest_noc_start_x", mcast_dest_noc_start_x},
                {"mcast_dest_noc_start_y", mcast_dest_noc_start_y},
                {"mcast_dest_noc_end_x", mcast_dest_noc_end_x},
                {"mcast_dest_noc_end_y", mcast_dest_noc_end_y},
                {"mcast_size", mcast_size},
                {"drain_core_x", drain_sync_core.x},
                {"drain_core_y", drain_sync_core.y}}};
        std::set<CoreRange> writer_core_set;
        for (const uint32_t core_id : core_ids) {
            const auto& core = sender_worker_cores[core_id];
            const size_t sender_stream = core_id % num_senders_per_link;
            const uint32_t link = core_id / num_senders_per_link;
            const auto& stream_device_offsets = device_offsets[sender_stream];
            const uint32_t num_targets = stream_device_offsets.size();
            writer_core_set.emplace(core);
            std::vector<uint32_t> targets;
            targets.reserve(writer_max_targets * writer_target_words);
            for (uint32_t i = 0; i < num_targets; ++i) {
                targets.push_back(stream_device_offsets[i]);
                targets.push_back(block_starts[sender_stream][link][i]);
                targets.push_back(block_ends[sender_stream][link][i]);
                targets.push_back(block_strides[sender_stream][link][i]);
                targets.push_back(completion_flags[sender_stream][link][i]);

                const int32_t device_offset = stream_device_offsets[i];
                const auto target_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
                    tensor_args.input_tensor,
                    mesh_coordinate,
                    device_offset,
                    effective_topology,
                    operation_attributes.cluster_axis);
                TT_FATAL(target_coord.has_value(), "No all-to-all target at device offset {}", device_offset);

                if (is_fabric_2d) {
                    const auto target_node_id = device->get_fabric_node_id(target_coord.value());
                    targets.push_back(*target_node_id.mesh_id);
                    targets.push_back(target_node_id.chip_id);
                    const auto target_drain_sync_core = get_target_drain_core(*target_coord);
                    targets.push_back(target_drain_sync_core.x);
                    targets.push_back(target_drain_sync_core.y);
                } else {
                    // The low-latency 1D header uses the second route field as a hop count.
                    targets.push_back(0);
                    targets.push_back(std::abs(device_offset));
                }
            }
            targets.resize(writer_max_targets * writer_target_words, 0);
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"stream", sender_stream}, {"link", link}, {"num_targets", num_targets}});
            writer_run_args.runtime_array_arg_values["targets"][core] = targets;
        }
        tt::tt_metal::WorkUnitSpec work_unit{
            .name = sender_writer.unique_id.get(),
            .kernels = {READER, sender_writer.unique_id},
            .target_nodes = CoreRangeSet(writer_core_set)};
        if (tilize_input) {
            work_unit.kernels.push_back(TILIZE);
        }
        spec.work_units.push_back(std::move(work_unit));
        spec.kernels.push_back(std::move(sender_writer));
        run_args.kernel_run_args.push_back(std::move(writer_run_args));
    }

    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = tensor_args.input_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = tensor_return_value.tensor_spec()}};
    spec.global_semaphore_parameters = {
        GlobalSemaphoreParameter{.unique_id = INIT_BARRIER}, GlobalSemaphoreParameter{.unique_id = FINAL_BARRIER}};
    run_args.tensor_args.emplace(INPUT, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, tensor_return_value.mesh_tensor());
    run_args.global_semaphore_args.emplace(INIT_BARRIER, std::cref(init_barrier_semaphore));
    run_args.global_semaphore_args.emplace(FINAL_BARRIER, std::cref(final_barrier_semaphore));

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts AllToAllAsyncGenericProgram::create_mesh_workload_artifacts(
    const AllToAllAsyncGenericParams& operation_attributes,
    const AllToAllAsyncGenericInputs& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto sub_device_id = operation_attributes.sub_device_id;
    auto subdevice = sub_device_id.has_value() ? *sub_device_id : mesh_device->get_sub_device_ids().at(0);
    const auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice);
    auto subdevices = {subdevice};

    // Resolve local topology and links once per cache miss. Routes and schedules are baked into
    // the workload and reused until its cache entry is cleared. The distributed drain-core
    // exchange stays in the launch path so ranks with asymmetric caches still enter it together.
    const auto& args = operation_attributes;
    const auto& input = tensor_args.input_tensor;
    const uint32_t num_links = args.num_links.has_value()
                                   ? *args.num_links
                                   : ttnn::operations::ccl::common::get_num_links(*mesh_device, args.cluster_axis);
    const auto fabric_config = tt::tt_fabric::GetFabricConfig(*mesh_device);
    const uint32_t axis = args.cluster_axis.value_or(0);
    const ResolvedRouting routing{
        .num_links = num_links,
        .topology = ttnn::ccl::convert_2d_to_1d_topology(
            ttnn::ccl::get_usable_topology(input, args.topology, args.cluster_axis)),
        .axis_topology = ttnn::ccl::get_axis_topology(input, fabric_config, axis),
        .axis_is_straight =
            !tt::tt_fabric::is_2d_fabric_config(fabric_config) || ttnn::ccl::is_axis_straight(*mesh_device, axis)};

    auto drain_mapping = args.drain_virtual_cores.empty() && tt::tt_fabric::is_2d_fabric_config(fabric_config)
                             ? gather_drain_virtual_cores(input, args.sub_device_id)
                             : DrainCoreMapping{args.drain_logical_core_candidates, args.drain_virtual_cores};
    const AllToAllAsyncGenericParams resolved_attributes{
        args.in_dim,
        args.out_dim,
        args.num_links,
        args.num_devices,
        args.output_mem_config,
        args.topology,
        args.sub_device_id,
        args.cluster_axis,
        std::move(drain_mapping.logical_core_candidates),
        std::move(drain_mapping.virtual_cores)};

    // Carried counters: prefer L1_SMALL over general L1.
    const auto sem_buffer_type = ttnn::ccl::prefer_l1_small_buffer_type(*mesh_device);
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);

    const auto& init_barrier_semaphore = artifacts.global_semaphores[0];
    const auto& final_barrier_semaphore = artifacts.global_semaphores[1];

    std::vector<ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram> programs;
    programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        programs.push_back(build_program_at(
            resolved_attributes,
            routing,
            coord,
            tensor_args,
            tensor_return_value,
            init_barrier_semaphore,
            final_barrier_semaphore));
    }
    artifacts.programs = ttnn::device_operation::merge_per_device_programs(std::move(programs), tensor_coords);

    return artifacts;
}

}  // namespace ttnn::experimental::prim
