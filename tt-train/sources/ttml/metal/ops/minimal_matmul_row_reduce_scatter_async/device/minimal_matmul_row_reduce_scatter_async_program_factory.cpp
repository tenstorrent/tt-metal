// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "minimal_matmul_row_reduce_scatter_async_program_factory.hpp"

#include <algorithm>
#include <internal/mesh_device.hpp>
#include <map>
#include <set>
#include <string>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <utility>
#include <vector>

#include "metal/common/program_utils.hpp"
#include "stripe_layout.hpp"
#include "ttnn/operations/cb_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/compute_throttle_utils.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async {
namespace {
constexpr const char* kKernelDir =
    "tt-train/sources/ttml/metal/ops/minimal_matmul_row_reduce_scatter_async/device/kernels/";
constexpr uint32_t kRtInputAddrIdx = 0;
constexpr uint32_t kRtOutputAddrIdx = 1;
constexpr uint32_t kRtBufferAddrIdx = 2;
constexpr uint32_t kRtLandedSemIdx = 14;
constexpr uint32_t kRtSenderBufferAddrIdx = 0;
constexpr uint32_t kRtSenderLandedSemIdx = 1;
constexpr uint32_t kRtSenderBarrierSemIdx = 3;  // with a start barrier, behind the ring index
// A sender gets as many packet slots as L1 has room for next to the matmul's CBs, up to this many.
constexpr uint32_t kMaxSendSlots = 16;
// Each send slot has its packet header in front of the payload (send_on_grid.cpp). The header area holds the fabric's
// packet header and is a whole number of alignment units, as is the slot, which keeps every payload aligned for DRAM
// reads.
constexpr uint32_t kSendSlotHeaderBytes = 192;
constexpr uint32_t kSendSlotAlignBytes = 64;
constexpr uint32_t kReadyStrideBytes = sizeof(mmrs::ProducerRecord);

std::pair<std::vector<ttnn::CoreCoord>, uint32_t> build_core_order_for_axis(
    const ttnn::CoreCoord& core,
    bool transpose_core_grid,
    uint32_t axis_length,
    tt::tt_metal::NOC noc,
    bool axis_is_x_when_not_transposed,
    const ttnn::CoreCoord& initial_endpoint) {
    std::vector<ttnn::CoreCoord> order;
    order.reserve(axis_length);
    order.push_back(initial_endpoint);
    const size_t current_axis_value = transpose_core_grid ? (axis_is_x_when_not_transposed ? core.y : core.x)
                                                          : (axis_is_x_when_not_transposed ? core.x : core.y);
    const bool increasing = (noc == tt::tt_metal::NOC::NOC_0);
    uint32_t index_of_current = 0;
    for (uint32_t worker_idx = 1; worker_idx < axis_length; ++worker_idx) {
        ttnn::CoreCoord worker_core = core;
        size_t& coord_to_modify = transpose_core_grid ? (axis_is_x_when_not_transposed ? worker_core.y : worker_core.x)
                                                      : (axis_is_x_when_not_transposed ? worker_core.x : worker_core.y);
        coord_to_modify = increasing ? worker_idx : (axis_length - worker_idx);
        if (coord_to_modify == current_axis_value) {
            index_of_current = worker_idx;
        }
        order.push_back(worker_core);
    }
    return {order, index_of_current};
}

ttnn::CoreCoord clamped_prev(const std::vector<ttnn::CoreCoord>& order, uint32_t index) {
    return order[index == 0 ? 0 : index - 1];
}

ttnn::CoreCoord clamped_next(const std::vector<ttnn::CoreCoord>& order, uint32_t index) {
    const auto last = static_cast<uint32_t>(order.size() - 1);
    return order[index >= last ? last : index + 1];
}

// On the sink row one data-mover kernel takes both operands, which frees a RISC for the fabric sender.
struct CoreRole {
    bool in0_injector;
    bool in1_injector;
    bool in0_sinks_in1;
    bool in1_sinks_in0;
    bool has_in0() const {
        return !in1_sinks_in0;
    }
    bool has_in1() const {
        return !in0_sinks_in1;
    }
};

CoreRole core_role(const ttnn::CoreCoord& core, bool transpose_core_grid, uint32_t sink_row) {
    const bool on_sink_row = core.y == sink_row;
    return CoreRole{
        .in0_injector = (transpose_core_grid ? core.y : core.x) == 0,
        .in1_injector = (transpose_core_grid ? core.x : core.y) == 0,
        .in0_sinks_in1 = on_sink_row && !transpose_core_grid,
        .in1_sinks_in0 = on_sink_row && transpose_core_grid};
}

struct SenderPlacement {
    ttnn::CoreCoord core;
    ttnn::CoreCoord virtual_core;
    uint32_t fabric_link = 0;  // the routing plane its packets leave on
};
}  // namespace

ttnn::device_operation::CachedProgram<MinimalMatmulRowReduceScatterAsyncProgramFactory::shared_variables_t>
MinimalMatmulRowReduceScatterAsyncProgramFactory::create_at(
    const MinimalMatmulRowReduceScatterAsyncParams& operation_attributes,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const MinimalMatmulRowReduceScatterAsyncInputs& tensor_args,
    ttnn::Tensor& tensor_return_value) {
    tt::tt_metal::Program program{};
    const ttnn::Tensor& input_tensor = tensor_args.input_tensor;
    const ttnn::Tensor& weight_tensor = tensor_args.weight_tensor;
    const ttnn::Tensor& ring_buffer = tensor_args.persistent_buffer;
    const ttnn::Tensor& output_tensor = tensor_return_value;
    const auto& config = operation_attributes.config;
    auto* device = input_tensor.device();

    // The ring is every device along cluster_axis. A device's ring index and neighbours come from its mesh coordinate.
    constexpr ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring;
    const auto& axis = operation_attributes.cluster_axis;
    const uint32_t ring_size = operation_attributes.ring_size;
    const uint32_t ring_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, mesh_coordinate, axis);
    // A device's forward and backward neighbour on the ring.
    const auto ring_neighbours = [&](const ttnn::MeshCoordinate& coord) {
        std::array<std::optional<ttnn::MeshCoordinate>, 2> peers = {
            ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, coord, 1, topology, axis),
            ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, coord, -1, topology, axis)};
        // Two devices are each other's neighbour both ways, whichever of them comes first on the mesh axis.
        if (ring_size == 2) {
            peers[0] = peers[1] = peers[0].has_value() ? peers[0] : peers[1];
        }
        TT_FATAL(
            peers[0].has_value() && peers[1].has_value(),
            "Device {} has no ring neighbour on mesh axis {}",
            coord,
            axis.value_or(0));
        return peers;
    };
    const auto neighbours = ring_neighbours(mesh_coordinate);
    const std::optional<ttnn::MeshCoordinate>& forward_coord = neighbours[mmrs::kForward];
    const std::optional<ttnn::MeshCoordinate>& backward_coord = neighbours[mmrs::kBackward];

    const auto grid_size =
        config.has_value() ? config.value().compute_with_storage_grid_size : device->compute_with_storage_grid_size();
    auto core_grid = ttnn::CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    auto num_cores = core_grid.size();

    auto in0_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    auto in0_tile_size = tt::tile_size(in0_data_format);
    auto in1_data_format = tt::tt_metal::datatype_to_dataformat_converter(weight_tensor.dtype());
    auto in1_tile_size = tt::tile_size(in1_data_format);
    auto output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    auto out_tile_size = tt::tile_size(output_data_format);
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);
    auto intermediate_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    auto intermediate_tile_size = tt::tile_size(intermediate_data_format);

    const bool transpose_a = operation_attributes.transpose_a;
    const bool transpose_b = operation_attributes.transpose_b;
    // in0 is stored [M, K], or [K, M] with transpose_a, and in1 [K, N], or [N, K] with transpose_b. in0's dims before
    // its last two are batch entries, stacked along its rows as stored: along M, or along K with transpose_a.
    const auto& in0_shape = input_tensor.padded_shape();
    const uint32_t entries = input_tensor.physical_volume() / (in0_shape[-2] * in0_shape[-1]);
    const uint32_t K = transpose_a ? entries * in0_shape[-2] : in0_shape[-1];
    const uint32_t M = input_tensor.physical_volume() / K;
    // The batch entries the kernels map rows for: those stacked along M.
    const uint32_t batch = transpose_a ? 1 : entries;
    const uint32_t N = weight_tensor.padded_shape()[transpose_b ? -2 : -1];
    const uint32_t M_tiles = M / tt::constants::TILE_HEIGHT;
    const uint32_t K_tiles = K / tt::constants::TILE_WIDTH;
    const uint32_t N_tiles = N / tt::constants::TILE_WIDTH;

    uint32_t M_block_tiles = kDefaultBlockTiles;
    uint32_t K_block_tiles = kDefaultBlockTiles;
    uint32_t N_block_tiles = kDefaultBlockTiles;
    uint32_t subblock_h = mmrs::kMinDstTiles;
    uint32_t subblock_w = 1;
    if (config.has_value()) {
        M_block_tiles = config.value().M_block_size;
        K_block_tiles = config.value().K_block_size;
        N_block_tiles = config.value().N_block_size;
        subblock_h = config.value().subblock_h;
        subblock_w = config.value().subblock_w;
    }

    // As in minimal_matmul: the bigger operand reads on the DRAM-read NOC, the smaller one also writes the output.
    auto small_input_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    auto small_input_risc = tt::tt_metal::DataMovementProcessor::RISCV_1;
    auto large_input_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());
    auto large_input_risc = tt::tt_metal::DataMovementProcessor::RISCV_0;
    const bool transpose_core_grid = rows_on_grid_x(M_tiles, N_tiles, ring_size, grid_size.x, grid_size.y);
    auto in0_noc = transpose_core_grid ? large_input_noc : small_input_noc;
    auto in0_risc = transpose_core_grid ? large_input_risc : small_input_risc;
    uint32_t in0_parallel_axis_cores = transpose_core_grid ? grid_size.x : grid_size.y;
    auto in1_noc = transpose_core_grid ? small_input_noc : large_input_noc;
    auto in1_risc = transpose_core_grid ? small_input_risc : large_input_risc;
    uint32_t in1_parallel_axis_cores = transpose_core_grid ? grid_size.y : grid_size.x;

    // The column chains end on this row.
    const uint32_t sink_row =
        build_core_order_for_axis({0, 0}, false, grid_size.y, large_input_noc, false, {0, 0}).first.back().y;

    // The product's rows are cut into one stripe per device. A stripe's rows are spread over the in0 chains and the
    // columns over the in1 chains. With transpose_a the in0 injectors get a narrower piece of the columns: they also
    // transpose in0 for their chain.
    const uint32_t num_dirs = operation_attributes.num_directions;
    const StripeLayout layout = make_stripe_layout(
        M_tiles,
        N_tiles,
        ring_size,
        in0_parallel_axis_cores,
        in1_parallel_axis_cores,
        M_block_tiles,
        N_block_tiles,
        num_dirs,
        transpose_a);
    const uint32_t K_blocks = tt::div_up(K_tiles, K_block_tiles);

    const uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    const uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
    const uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;
    constexpr uint32_t double_buffer_factor = 2;
    // The output CB holds the block compute is packing and the one before it, which waits to be written or, with L1
    // staging, to be read by the sender.
    constexpr uint32_t out_cb_blocks = double_buffer_factor;
    tt::tt_metal::create_cb(
        mmrs::kIn0Cb, program, core_grid, in0_tile_size, in0_block_num_tiles * double_buffer_factor, in0_data_format);
    tt::tt_metal::create_cb(
        mmrs::kIn1Cb, program, core_grid, in1_tile_size, in1_block_num_tiles * double_buffer_factor, in1_data_format);
    tt::tt_metal::create_cb(
        mmrs::kOutCb, program, core_grid, out_tile_size, out_block_num_tiles * out_cb_blocks, output_data_format);
    // Partials accumulate here (packer L1 accumulation) before being copied out in the output format.
    tt::tt_metal::create_cb(
        mmrs::kPartialsCb, program, core_grid, intermediate_tile_size, out_block_num_tiles, intermediate_data_format);
    // The running sum the previous device sent for a block, read back from the persistent buffer for compute to add.
    tt::tt_metal::create_cb(
        mmrs::kIncomingCb, program, core_grid, out_tile_size, out_block_num_tiles, output_data_format);

    // The matmul cores are dealt over the links: a core hands its running sums to its link's sender of each direction.
    const uint32_t num_links = operation_attributes.num_links;
    const std::vector<std::vector<uint32_t>> producers_by_link = assign_producers(num_cores, num_links);
    const auto max_producers = static_cast<uint32_t>(producers_by_link.front().size());
    std::vector<uint32_t> link_of_core(num_cores);
    for (uint32_t link = 0; link < num_links; ++link) {
        for (const uint32_t core_index : producers_by_link[link]) {
            link_of_core[core_index] = link;
        }
    }
    const uint32_t ready_bytes = max_producers * kReadyStrideBytes;  // a sender's ready table
    const uint32_t tiles_per_packet = kTilesPerPacket;
    TT_FATAL(
        tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() >= tiles_per_packet * out_tile_size,
        "The fabric packet payload ({} B) must hold {} output tiles of {} B",
        tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(),
        tiles_per_packet,
        out_tile_size);
    const uint64_t slot_bytes = kSendSlotHeaderBytes + (static_cast<uint64_t>(tiles_per_packet) * out_tile_size);
    TT_FATAL(
        tt::tt_fabric::get_tt_fabric_packet_header_size_bytes() <= kSendSlotHeaderBytes &&
            slot_bytes % kSendSlotAlignBytes == 0,
        "Fabric packet header ({} B) or send slot ({} B) does not fit the senders' slot layout",
        tt::tt_fabric::get_tt_fabric_packet_header_size_bytes(),
        slot_bytes);
    std::vector<ttnn::CoreCoord> in0_injector_cores;
    for (uint32_t y = 0; y < grid_size.y; ++y) {
        for (uint32_t x = 0; x < grid_size.x; ++x) {
            if (core_role({x, y}, transpose_core_grid, sink_row).in0_injector) {
                in0_injector_cores.emplace_back(x, y);
            }
        }
    }
    const ttnn::CoreRangeSet in0_injectors(in0_injector_cores);
    // transpose_a: an in0 injector's compute kernel transposes every in0 block into a CB of its own, and a token in
    // another one tells the data mover that the block is there to forward.
    if (transpose_a) {
        tt::tt_metal::create_cb(
            mmrs::kIn0TransposedCb, program, in0_injectors, in0_tile_size, in0_block_num_tiles, in0_data_format);
        tt::tt_metal::create_cb(mmrs::kTransposedReadyCb, program, in0_injectors, in0_tile_size, 1, in0_data_format);
    }
    // A sender's packet slots and ready table go into the L1 the matmul's CBs leave free: as many slots as fit, up to
    // kMaxSendSlots, in pairs (a filling and a sending half).
    const uint64_t matmul_cb_bytes = tt::tt_metal::calculate_total_cb_size(program);
    const uint64_t free_l1 = ttml::metal::available_l1_bytes(*device);
    TT_FATAL(
        matmul_cb_bytes + ready_bytes + kSendSlotAlignBytes < free_l1,
        "The matmul's circular buffers ({} B) do not fit in L1 ({} B free); use smaller blocks",
        matmul_cb_bytes,
        free_l1);
    const uint64_t fit = (free_l1 - matmul_cb_bytes - ready_bytes - kSendSlotAlignBytes) / slot_bytes;
    const uint32_t grid_send_slots = tt::round_down(static_cast<uint32_t>(std::min<uint64_t>(kMaxSendSlots, fit)), 2U);
    TT_FATAL(
        grid_send_slots >= 2,
        "The matmul's circular buffers leave no L1 for the fabric senders' packets on the sink row; use smaller "
        "blocks");

    // Chain handshake: a core with room bumps its upstream's sender semaphore, the upstream writes the block and
    // flips the core's receiver semaphore to VALID.
    auto in0_sender_semaphore_id = tt::tt_metal::CreateSemaphore(program, core_grid, INVALID);
    auto in0_receiver_semaphore_id = tt::tt_metal::CreateSemaphore(program, core_grid, INVALID);
    auto in0_valid_semaphore_id = tt::tt_metal::CreateSemaphore(program, core_grid, VALID);
    auto in1_sender_semaphore_id = tt::tt_metal::CreateSemaphore(program, core_grid, INVALID);
    auto in1_receiver_semaphore_id = tt::tt_metal::CreateSemaphore(program, core_grid, INVALID);
    auto in1_valid_semaphore_id = tt::tt_metal::CreateSemaphore(program, core_grid, VALID);
    // Per direction: through `go` a sender publishes where a core's record is in its ready table, and with L1 staging
    // `taken` counts the blocks the sender has read out of the core's output CB.
    const std::array<uint32_t, 2> go_semaphore_ids = {
        tt::tt_metal::CreateSemaphore(program, core_grid, 0), tt::tt_metal::CreateSemaphore(program, core_grid, 0)};
    const std::array<uint32_t, 2> taken_semaphore_ids = {
        tt::tt_metal::CreateSemaphore(program, core_grid, 0), tt::tt_metal::CreateSemaphore(program, core_grid, 0)};
    const bool stage_in_l1 = layout.stages_in_l1(K_tiles, max_producers, tiles_per_packet);

    // The smaller operand's mover writes the output (and it is the one that talks to the senders).
    const bool in0_is_output_writer = !transpose_core_grid;
    const bool in1_is_output_writer = transpose_core_grid;

    auto dm_compile_args = [&](uint32_t input_tile_size,
                               uint32_t sender_sem,
                               uint32_t receiver_sem,
                               uint32_t valid_sem,
                               bool is_output_writer,
                               bool is_injector,
                               bool sink_other,
                               uint32_t other_sender_sem,
                               uint32_t other_receiver_sem,
                               const ttnn::Tensor& own_input) {
        std::vector<uint32_t> args = {
            M_tiles,
            K_tiles,
            K_blocks,
            N_tiles,
            M_block_tiles,
            K_block_tiles,
            N_block_tiles,
            layout.m_piece_tiles,
            layout.M_blocks,
            layout.N_blocks,
            input_tile_size,
            out_tile_size,
            sender_sem,
            receiver_sem,
            valid_sem,
            static_cast<uint32_t>(is_output_writer),
            static_cast<uint32_t>(is_injector),
            ring_size,
            layout.stripe_tiles,
            num_dirs,
            static_cast<uint32_t>(transpose_b),
            static_cast<uint32_t>(sink_other),
            other_sender_sem,
            other_receiver_sem,
            go_semaphore_ids[0],
            go_semaphore_ids[1],
            static_cast<uint32_t>(transpose_a),
            taken_semaphore_ids[0],
            taken_semaphore_ids[1],
            static_cast<uint32_t>(stage_in_l1),
            batch,
        };
        TT_FATAL(
            args.size() == mmrs::kDmScalarCtArgs, "The data movers read {} scalar arguments", mmrs::kDmScalarCtArgs);
        tt::tt_metal::TensorAccessorArgs(*own_input.buffer()).append_to(args);
        tt::tt_metal::TensorAccessorArgs(*output_tensor.buffer()).append_to(args);
        tt::tt_metal::TensorAccessorArgs(*ring_buffer.buffer()).append_to(args);
        return args;
    };

    const std::string in0_source = std::string(kKernelDir) + "dataflow/dm_in0.cpp";
    const std::string in1_source = std::string(kKernelDir) + "dataflow/dm_in1.cpp";

    // Cores with the same (injector, sink row) role share one kernel.
    std::map<std::pair<bool, bool>, std::vector<ttnn::CoreCoord>> in0_groups;
    std::map<std::pair<bool, bool>, std::vector<ttnn::CoreCoord>> in1_groups;
    for (uint32_t y = 0; y < grid_size.y; ++y) {
        for (uint32_t x = 0; x < grid_size.x; ++x) {
            const ttnn::CoreCoord core{x, y};
            const CoreRole role = core_role(core, transpose_core_grid, sink_row);
            if (role.has_in0()) {
                in0_groups[{role.in0_injector, role.in0_sinks_in1}].emplace_back(core);
            }
            if (role.has_in1()) {
                in1_groups[{role.in1_injector, role.in1_sinks_in0}].emplace_back(core);
            }
        }
    }

    std::map<std::pair<bool, bool>, tt::tt_metal::KernelHandle> in0_kernels;
    for (const auto& [key, group_cores] : in0_groups) {
        const auto [injector, sinks_in1] = key;
        in0_kernels[key] = tt::tt_metal::CreateKernel(
            program,
            in0_source,
            ttnn::CoreRangeSet(group_cores),
            tt::tt_metal::DataMovementConfig{
                .processor = in0_risc,
                .noc = in0_noc,
                .compile_args = dm_compile_args(
                    in0_tile_size,
                    in0_sender_semaphore_id,
                    in0_receiver_semaphore_id,
                    in0_valid_semaphore_id,
                    in0_is_output_writer,
                    injector,
                    sinks_in1,
                    in1_sender_semaphore_id,
                    in1_receiver_semaphore_id,
                    input_tensor)});
    }
    std::map<std::pair<bool, bool>, tt::tt_metal::KernelHandle> in1_kernels;
    for (const auto& [key, group_cores] : in1_groups) {
        const auto [injector, sinks_in0] = key;
        in1_kernels[key] = tt::tt_metal::CreateKernel(
            program,
            in1_source,
            ttnn::CoreRangeSet(group_cores),
            tt::tt_metal::DataMovementConfig{
                .processor = in1_risc,
                .noc = in1_noc,
                .compile_args = dm_compile_args(
                    in1_tile_size,
                    in1_sender_semaphore_id,
                    in1_receiver_semaphore_id,
                    in1_valid_semaphore_id,
                    in1_is_output_writer,
                    injector,
                    sinks_in0,
                    in0_sender_semaphore_id,
                    in0_receiver_semaphore_id,
                    weight_tensor)});
    }

    std::map<std::string, std::string> compute_defines;
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device->arch(),
        num_cores,
        compute_defines,
        ttnn::get_throttle_level(operation_attributes.compute_kernel_config));
    auto create_compute = [&](const ttnn::CoreRangeSet& cores, uint32_t n_width, bool transposes_in0) {
        tt::tt_metal::CreateKernel(
            program,
            std::string(kKernelDir) + "compute/compute.cpp",
            cores,
            tt::tt_metal::ComputeConfig{
                .math_fidelity = math_fidelity,
                .fp32_dest_acc_en = fp32_dest_acc_en,
                .dst_full_sync_en = dst_full_sync_en,
                .math_approx_mode = math_approx_mode,
                .compile_args =
                    {K_blocks,
                     M_block_tiles,
                     K_block_tiles,
                     N_block_tiles,
                     layout.M_blocks,
                     layout.N_blocks,
                     subblock_h,
                     subblock_w,
                     layout.m_piece_tiles,
                     n_width,
                     ring_size,
                     static_cast<uint32_t>(transpose_b),
                     static_cast<uint32_t>(transposes_in0)},
                .defines = compute_defines});
    };
    // With transpose_a the in0 injectors have a compute kernel of their own: it transposes in0, and its blocks are cut
    // for their narrower piece of the columns.
    if (transpose_a) {
        create_compute(in0_injectors, layout.n_first, true);
        create_compute(ttnn::CoreRangeSet(core_grid).subtract(in0_injectors), layout.n_piece_tiles, false);
    } else {
        create_compute(ttnn::CoreRangeSet(core_grid), layout.n_piece_tiles, false);
    }

    // Senders run on the sink row's free data movers, one per link and direction. Each one takes the free column with
    // the fewest NOC hops to the worker closest to its link's Ethernet core: its packets leave on large_input_noc.
    // As a function of the device: the start barrier needs the neighbours' sender cores too.
    const auto sender_placements_at = [&](const ttnn::MeshCoordinate& coord) {
        std::array<std::vector<SenderPlacement>, 2> senders_by_dir;
        const tt::tt_metal::IDevice* chip = tt::tt_metal::internal::get_device(*device, coord);
        const auto src_node_id = device->get_fabric_node_id(coord);
        const auto peers = ring_neighbours(coord);
        std::set<uint32_t> sender_columns;
        for (uint32_t link = 0; link < num_links; ++link) {
            for (uint32_t dir = 0; dir < num_dirs; ++dir) {
                const auto peer_node_id = device->get_fabric_node_id(peers[dir].value());
                const auto fabric_links =
                    tt::tt_fabric::get_forwarding_link_indices(*device, src_node_id, peer_node_id);
                TT_FATAL(
                    link < fabric_links.size(),
                    "num_links={} but only {} fabric links lead to the neighbour in direction {}",
                    num_links,
                    fabric_links.size(),
                    dir);
                const ttnn::CoreCoord eth_core =
                    tt::tt_fabric::get_forwarding_eth_core(*device, src_node_id, peer_node_id, fabric_links[link]);
                const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                    *chip, eth_core, large_input_noc);
                std::optional<uint32_t> best_column;
                uint32_t best_hops = 0;
                for (uint32_t x = 0; x < grid_size.x; ++x) {
                    if (sender_columns.contains(x)) {
                        continue;
                    }
                    const uint32_t hops =
                        closest.distance_in_noc_hops +
                        tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                            device, coord, ttnn::CoreCoord{x, sink_row}, closest.logical_coord, large_input_noc);
                    if (!best_column.has_value() || hops < best_hops) {
                        best_column = x;
                        best_hops = hops;
                    }
                }
                TT_FATAL(
                    best_column.has_value(),
                    "No free core on the sink row for the sender of link {} in direction {}: {} senders need {} "
                    "columns",
                    link,
                    dir,
                    num_dirs * num_links,
                    grid_size.x);
                sender_columns.insert(*best_column);
                const ttnn::CoreCoord core{*best_column, sink_row};
                senders_by_dir[dir].push_back({core, device->worker_core_from_logical_core(core), fabric_links[link]});
            }
        }
        return senders_by_dir;
    };
    const std::array<std::vector<SenderPlacement>, 2> senders_by_dir = sender_placements_at(mesh_coordinate);
    // A direction none of a core's N blocks travels in has nothing to send.
    const std::array<bool, 2> dir_active = {
        layout.blocks_per_step(mmrs::kForward) > 0, layout.blocks_per_step(mmrs::kBackward) > 0};

    // Rows deal with a finished block at different K blocks so the writes don't all hit the NOC at once.
    const uint32_t k_blocks_per_core = tt::div_up(K_blocks, static_cast<uint32_t>(grid_size.y));

    auto cores = corerange_to_cores(core_grid, num_cores, true);
    std::vector<shared_variables_t::CoreKernels> core_kernel_list;
    core_kernel_list.reserve(cores.size());
    const std::array<uint32_t, 2> landed_sem_addrs = {
        static_cast<uint32_t>(operation_attributes.semaphores[0].address()),
        static_cast<uint32_t>(operation_attributes.semaphores[1].address())};
    std::vector<ttnn::CoreCoord> virtual_cores;
    virtual_cores.reserve(cores.size());
    for (uint32_t core_index = 0; core_index < cores.size(); ++core_index) {
        const auto& core = cores[core_index];
        virtual_cores.push_back(device->worker_core_from_logical_core(core));
        const uint32_t in0_idx = transpose_core_grid ? core.x : core.y;
        const uint32_t in1_idx = transpose_core_grid ? core.y : core.x;

        // Injectors of this core's row and column chains.
        ttnn::CoreCoord left_core = {(std::size_t)0, (std::size_t)core.y};
        ttnn::CoreCoord top_core = {(std::size_t)core.x, (std::size_t)0};
        auto [in0_core_order, in0_core_order_index] = build_core_order_for_axis(
            core,
            transpose_core_grid,
            in1_parallel_axis_cores,
            in0_noc,
            true,
            (transpose_core_grid ? top_core : left_core));
        auto [in1_core_order, in1_core_order_index] = build_core_order_for_axis(
            core,
            transpose_core_grid,
            in0_parallel_axis_cores,
            in1_noc,
            false,
            (transpose_core_grid ? left_core : top_core));
        auto in0_prev = device->worker_core_from_logical_core(clamped_prev(in0_core_order, in0_core_order_index));
        auto in0_next = device->worker_core_from_logical_core(clamped_next(in0_core_order, in0_core_order_index));
        auto in1_prev = device->worker_core_from_logical_core(clamped_prev(in1_core_order, in1_core_order_index));
        auto in1_next = device->worker_core_from_logical_core(clamped_next(in1_core_order, in1_core_order_index));

        const uint32_t defer_write_k_block = std::min(static_cast<uint32_t>(core.y) * k_blocks_per_core, K_blocks - 1);
        const bool is_in0_sink = core == in0_core_order.back();
        const bool is_in1_sink = core == in1_core_order.back();
        // This core's piece of every stripe, and the link whose senders take its running sums.
        const mmrs::Span m_piece = layout.m_piece(in0_idx);
        const mmrs::Span n_piece = layout.n_piece(in1_idx);
        const uint32_t link = link_of_core[core_index];

        auto dm_runtime_args =
            [&](uint32_t input_addr, bool is_sink, const ttnn::CoreCoord& next, const ttnn::CoreCoord& prev) {
                std::vector<uint32_t> args = {
                    input_addr,
                    output_tensor.buffer()->address(),
                    ring_buffer.buffer()->address(),
                    static_cast<uint32_t>(is_sink),
                    static_cast<uint32_t>(next.x),
                    static_cast<uint32_t>(next.y),
                    static_cast<uint32_t>(prev.x),
                    static_cast<uint32_t>(prev.y),
                    m_piece.start,
                    m_piece.size,
                    n_piece.start,
                    n_piece.size,
                    defer_write_k_block,
                    ring_index,
                    landed_sem_addrs[0],
                    landed_sem_addrs[1],
                };
                // The core's sender in each direction.
                for (uint32_t dir = 0; dir < 2; ++dir) {
                    const bool has_sender = dir < num_dirs;
                    const ttnn::CoreCoord sender =
                        has_sender ? senders_by_dir[dir][link].virtual_core : ttnn::CoreCoord{0, 0};
                    args.insert(args.end(), {static_cast<uint32_t>(sender.x), static_cast<uint32_t>(sender.y)});
                }
                return args;
            };

        std::vector<uint32_t> in1_args =
            dm_runtime_args(weight_tensor.buffer()->address(), is_in1_sink, in1_next, in1_prev);
        std::vector<uint32_t> in0_args =
            dm_runtime_args(input_tensor.buffer()->address(), is_in0_sink, in0_next, in0_prev);

        const CoreRole role = core_role(core, transpose_core_grid, sink_row);
        shared_variables_t::CoreKernels core_kernels{.core = core};
        // A sink-row kernel also receives the other operand, so it needs that chain's previous core.
        if (role.has_in0()) {
            if (role.in0_sinks_in1) {
                in0_args.insert(in0_args.end(), {static_cast<uint32_t>(in1_prev.x), static_cast<uint32_t>(in1_prev.y)});
            }
            core_kernels.in0 = in0_kernels.at({role.in0_injector, role.in0_sinks_in1});
            tt::tt_metal::SetRuntimeArgs(program, *core_kernels.in0, core, in0_args);
        }
        if (role.has_in1()) {
            if (role.in1_sinks_in0) {
                in1_args.insert(in1_args.end(), {static_cast<uint32_t>(in0_prev.x), static_cast<uint32_t>(in0_prev.y)});
            }
            core_kernels.in1 = in1_kernels.at({role.in1_injector, role.in1_sinks_in0});
            tt::tt_metal::SetRuntimeArgs(program, *core_kernels.in1, core, in1_args);
        }
        core_kernel_list.push_back(core_kernels);
    }

    std::vector<shared_variables_t::Sender> senders;
    const auto [forward_route, backward_route] = ttnn::ccl::get_forward_backward_line_unicast_configuration(
        mesh_coordinate, forward_coord, backward_coord, device);
    // With a start barrier a sender needs the core of the sender that writes back to it.
    const bool start_barrier = operation_attributes.barrier_semaphore.has_value();
    std::array<std::array<std::vector<SenderPlacement>, 2>, 2> neighbour_senders;
    if (start_barrier) {
        neighbour_senders = {sender_placements_at(forward_coord.value()), sender_placements_at(backward_coord.value())};
    }

    for (uint32_t link = 0; link < num_links; ++link) {
        for (uint32_t dir = 0; dir < num_dirs; ++dir) {
            // No sender for a direction with nothing to send, unless the start barrier needs its handshake.
            if (!dir_active[dir] && !start_barrier) {
                continue;
            }
            const auto& neighbour = dir == mmrs::kForward ? forward_coord : backward_coord;
            const SenderPlacement& placement = senders_by_dir[dir][link];
            const ttnn::CoreCoord send_core = placement.core;
            const std::vector<uint32_t>& producers = producers_by_link[link];

            // Packet slots (header + payload each), plus one alignment unit of slack so the kernel can align the base.
            tt::tt_metal::create_cb(
                mmrs::kSendSlotsCb,
                program,
                send_core,
                kSendSlotAlignBytes,
                ((grid_send_slots * slot_bytes) / kSendSlotAlignBytes) + 1,
                tt::DataFormat::UInt32);
            // The ready table: one record per producer, which the producers write to over the NOC.
            tt::tt_metal::create_cb(
                mmrs::kReadyTableCb, program, send_core, kReadyStrideBytes, max_producers, tt::DataFormat::UInt32);
            std::vector<uint32_t> send_ct = {
                out_tile_size,
                tiles_per_packet,
                grid_send_slots,
                kSendSlotHeaderBytes,
                N_tiles,
                layout.stripe_tiles,
                layout.m_piece_tiles,
                layout.M_blocks,
                layout.N_blocks,
                num_dirs,
                dir,
                ring_size,
                go_semaphore_ids[dir],
                M_block_tiles,
                N_block_tiles,
                out_cb_blocks,
                taken_semaphore_ids[dir],
                static_cast<uint32_t>(stage_in_l1),
                static_cast<uint32_t>(start_barrier)};
            TT_FATAL(
                send_ct.size() == mmrs::kSendScalarCtArgs,
                "The sender reads {} scalar arguments",
                mmrs::kSendScalarCtArgs);
            const auto& route = dir == mmrs::kForward ? forward_route : backward_route;
            send_ct.insert(send_ct.end(), route.begin(), route.end());
            tt::tt_metal::TensorAccessorArgs(*ring_buffer.buffer()).append_to(send_ct);
            auto send_id = tt::tt_metal::CreateKernel(
                program,
                std::string(kKernelDir) + "dataflow/send_on_grid.cpp",
                send_core,
                tt::tt_metal::DataMovementConfig{
                    .processor = large_input_risc, .noc = large_input_noc, .compile_args = send_ct});
            std::vector<uint32_t> send_rt = {ring_buffer.buffer()->address(), landed_sem_addrs[dir], ring_index};
            if (start_barrier) {
                // The sender on the neighbour that writes into this device over this link: the other
                // direction's, or on a ring of 2 (one direction) the neighbour's own.
                const uint32_t writer_dir = num_dirs == 2 ? 1U - dir : dir;
                const ttnn::CoreCoord barrier_peer = neighbour_senders[dir][writer_dir][link].virtual_core;
                send_rt.insert(
                    send_rt.end(),
                    {static_cast<uint32_t>(operation_attributes.barrier_semaphore->address()),
                     static_cast<uint32_t>(barrier_peer.x),
                     static_cast<uint32_t>(barrier_peer.y)});
            }
            // Router connection for this link; the kernel opens it with open_connections.
            tt::tt_fabric::append_routing_plane_connection_manager_rt_args(
                *device,
                device->get_fabric_node_id(mesh_coordinate),
                {device->get_fabric_node_id(neighbour.value())},
                {placement.fabric_link},
                program,
                send_id,
                send_core,
                send_rt,
                tt::tt_fabric::FabricApiType::Linear);
            // The producers: where each core is and its piece of every stripe. The sender works out the blocks' regions
            // from that itself.
            send_rt.push_back(static_cast<uint32_t>(producers.size()));
            for (const uint32_t core_index : producers) {
                const auto& core = cores[core_index];
                const mmrs::Span m_piece = layout.m_piece(transpose_core_grid ? core.x : core.y);
                const mmrs::Span n_piece = layout.n_piece(transpose_core_grid ? core.y : core.x);
                send_rt.insert(
                    send_rt.end(),
                    {static_cast<uint32_t>(virtual_cores[core_index].x),
                     static_cast<uint32_t>(virtual_cores[core_index].y),
                     m_piece.start,
                     m_piece.size,
                     n_piece.start,
                     n_piece.size});
            }
            tt::tt_metal::SetRuntimeArgs(program, send_id, send_core, send_rt);
            senders.push_back({.core = send_core, .kernel = send_id, .dir = dir});
        }
    }

    return {
        std::move(program), shared_variables_t{.cores = std::move(core_kernel_list), .senders = std::move(senders)}};
}

void MinimalMatmulRowReduceScatterAsyncProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const MinimalMatmulRowReduceScatterAsyncParams& operation_attributes,
    const MinimalMatmulRowReduceScatterAsyncInputs& tensor_args,
    ttnn::Tensor& tensor_return_value) {
    const uint32_t in0_addr = tensor_args.input_tensor.buffer()->address();
    const uint32_t in1_addr = tensor_args.weight_tensor.buffer()->address();
    const uint32_t out_addr = tensor_return_value.buffer()->address();
    const uint32_t buffer_addr = tensor_args.persistent_buffer.buffer()->address();
    const std::array<uint32_t, 2> landed_sem_addrs = {
        static_cast<uint32_t>(operation_attributes.semaphores[0].address()),
        static_cast<uint32_t>(operation_attributes.semaphores[1].address())};

    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        const auto vars_it = cached_workload.shared_variables.find(range);
        TT_FATAL(
            vars_it != cached_workload.shared_variables.end(),
            "No cached program state for mesh coordinate range {}: the cached workload does not match its programs.",
            range);
        const auto& vars = vars_it->second;
        std::map<tt::tt_metal::KernelHandle, std::vector<std::vector<tt::tt_metal::RuntimeArgsData>>*> args_by_kernel;
        auto core_args = [&](tt::tt_metal::KernelHandle kernel,
                             const ttnn::CoreCoord& core) -> tt::tt_metal::RuntimeArgsData& {
            auto [it, inserted] = args_by_kernel.try_emplace(kernel, nullptr);
            if (inserted) {
                it->second = &GetRuntimeArgs(program, kernel);
            }
            return (*it->second)[core.x][core.y];
        };
        auto patch_dm = [&](tt::tt_metal::KernelHandle kernel, const ttnn::CoreCoord& core, uint32_t input_addr) {
            auto& args = core_args(kernel, core);
            args[kRtInputAddrIdx] = input_addr;
            args[kRtOutputAddrIdx] = out_addr;
            args[kRtBufferAddrIdx] = buffer_addr;
            args[kRtLandedSemIdx] = landed_sem_addrs[0];
            args[kRtLandedSemIdx + 1] = landed_sem_addrs[1];
        };
        for (const auto& [core, in0_kernel, in1_kernel] : vars.cores) {
            if (in0_kernel.has_value()) {
                patch_dm(*in0_kernel, core, in0_addr);
            }
            if (in1_kernel.has_value()) {
                patch_dm(*in1_kernel, core, in1_addr);
            }
        }
        for (const auto& sender : vars.senders) {
            auto& sender_args = core_args(sender.kernel, sender.core);
            sender_args[kRtSenderBufferAddrIdx] = buffer_addr;
            sender_args[kRtSenderLandedSemIdx] = landed_sem_addrs[sender.dir];
            if (operation_attributes.barrier_semaphore.has_value()) {
                sender_args[kRtSenderBarrierSemIdx] =
                    static_cast<uint32_t>(operation_attributes.barrier_semaphore->address());
            }
        }
    }
}
}  // namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async
