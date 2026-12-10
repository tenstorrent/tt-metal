// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Raw per-DRAM-bank copy of one tensor's shard between two chips on a row or a column of the mesh.
//
// src and dst share one TensorSpec, so bank b of dst holds exactly the bytes of bank b of src: the op copies
// [address, address + aligned_size_per_bank) of every DRAM bank and never looks at pages. A remote move runs
// `num_links` lanes; lane h is core (h, 0) on both chips, owns banks h, h + num_links, ..., and sends over
// fabric link h. A local move runs one core per bank and no fabric.
//
// Remote handshake, per lane, on two caller-owned GlobalSemaphores (READY on the sender, DONE on the receiver):
//   1. The receiver's program starts only after every earlier program on its chip ended, so dst is free. It
//      adds its chip's bit (1 << linear mesh index) to the sender lane's READY word over fabric.
//   2. The sender waits for that bit and clears it with an atomic add. Bits, not a count, because a receiver
//      of a later move can signal before this one's receiver does.
//   3. The sender streams the banks, then adds 1 to the receiver lane's DONE word with a flushing atomic: it
//      lands after every data packet of the connection.
//   4. The receiver waits for DONE, resets it and ends; later programs on its chip see the whole copy.

#include "move_expert_slot_program_factory.hpp"

#include <cstdlib>
#include <vector>

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::experimental::prim {

namespace {

constexpr auto kReaderKernel =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/move_expert_slot/device/kernels/"
    "reader_move_expert_slot.cpp";
constexpr auto kWriterKernel =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/move_expert_slot/device/kernels/"
    "writer_move_expert_slot.cpp";
constexpr auto kReceiverKernel =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/move_expert_slot/device/kernels/"
    "receiver_move_expert_slot.cpp";
constexpr uint32_t kStageCb = tt::CBIndex::c_0;
constexpr uint32_t kChunksPerBatch = 8;
constexpr uint32_t kStageBatches = 2;
constexpr uint32_t kLocalChunkBytes = 8 * 1024;

}  // namespace

tt::tt_metal::ProgramDescriptor MoveExpertSlotProgramFactory::create_descriptor(
    const MoveExpertSlotParams& operation_attributes,
    const MoveExpertSlotInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& src_coord = operation_attributes.src_coord;
    const auto& dst_coord = operation_attributes.dst_coord;
    const auto& coord = mesh_dispatch_coordinate.value();
    const bool local = src_coord == dst_coord;
    if (coord != src_coord && coord != dst_coord) {
        return {};
    }

    auto* mesh_device = tensor_args.src.device();
    auto* src_buffer = tensor_args.src.buffer();
    auto* dst_buffer = tensor_return_value.buffer();
    const uint32_t dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const uint32_t bytes_per_bank = src_buffer->aligned_size_per_bank();
    const uint32_t lanes = local ? dram_banks : operation_attributes.num_links;
    const tt::tt_metal::CoreRangeSet lane_cores(
        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord(0, 0), tt::tt_metal::CoreCoord(lanes - 1, 0)));

    const auto& shape = mesh_device->get_view().shape();
    const uint32_t dim = src_coord[0] == dst_coord[0] ? 1 : 0;
    const int32_t delta = static_cast<int32_t>(dst_coord[dim]) - static_cast<int32_t>(src_coord[dim]);
    const uint32_t hops = std::abs(delta);
    const int32_t step = delta > 0 ? 1 : -1;
    const bool sends = coord == src_coord;
    const auto& peer_coord = sends ? dst_coord : src_coord;

    tt::tt_metal::ProgramDescriptor desc;
    const uint32_t ready_bit = 1u << dst_coord.to_linear_index(shape);
    // Lane h: core (h, 0) and fabric link h.
    auto handshake_args = [&](const tt::tt_metal::CoreCoord& core) {
        const auto next_coord = coord.get_neighbor(
            shape, sends ? step : -step, static_cast<int32_t>(dim), ttnn::MeshCoordinate::BoundaryMode::NONE);
        TT_FATAL(next_coord.has_value(), "move_expert_slot: {} has no neighbor toward {}", coord, peer_coord);
        const auto this_node = mesh_device->get_fabric_node_id(coord);
        const auto next_node = mesh_device->get_fabric_node_id(*next_coord);
        const auto links = tt::tt_fabric::get_forwarding_link_indices(*mesh_device, this_node, next_node);
        TT_FATAL(
            links.size() >= lanes,
            "move_expert_slot: {} links requested, {} toward {} from {}",
            lanes,
            links.size(),
            peer_coord,
            coord);
        const auto peer_core = mesh_device->worker_core_from_logical_core(core);
        std::vector<uint32_t> args = {
            hops,
            operation_attributes.ready_semaphore_address,
            operation_attributes.done_semaphore_address,
            ready_bit,
            static_cast<uint32_t>(peer_core.x),
            static_cast<uint32_t>(peer_core.y)};
        tt::tt_fabric::append_fabric_connection_rt_args(
            *mesh_device, this_node, next_node, links[core.x], desc, core, args);
        return args;
    };

    if (!sends) {
        tt::tt_metal::KernelDescriptor receiver;
        receiver.kernel_source = kReceiverKernel;
        receiver.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        receiver.core_ranges = lane_cores;
        receiver.config = tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default};
        for (const auto& core : tt::tt_metal::corerange_to_cores(lane_cores, std::nullopt, true)) {
            tt::tt_metal::KernelDescriptor::RTArgList args;
            args.append(handshake_args(core));
            receiver.emplace_runtime_args(core, args);
        }
        desc.kernels.push_back(std::move(receiver));
        return desc;
    }

    const uint32_t chunk_bytes = local
                                     ? kLocalChunkBytes
                                     : tt::round_down(
                                           static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes()),
                                           tt::tt_metal::hal::get_dram_alignment());
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = kStageBatches * kChunksPerBatch * chunk_bytes,
        .core_ranges = lane_cores,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(kStageCb),
            .data_format = tt::DataFormat::RawUInt32,
            .page_size = chunk_bytes,
        }}},
    });

    tt::tt_metal::KernelDescriptor reader;
    reader.kernel_source = kReaderKernel;
    reader.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = lane_cores;
    reader.compile_time_args = {kStageCb, chunk_bytes, kChunksPerBatch};
    reader.config = tt::tt_metal::DataMovementConfigDescriptor{
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_1, .noc = tt::tt_metal::NOC::RISCV_1_default};

    tt::tt_metal::KernelDescriptor writer;
    writer.kernel_source = kWriterKernel;
    writer.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = lane_cores;
    writer.compile_time_args = {kStageCb, chunk_bytes, kChunksPerBatch, static_cast<uint32_t>(!local)};
    writer.config = tt::tt_metal::DataMovementConfigDescriptor{
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default};

    for (const auto& core : tt::tt_metal::corerange_to_cores(lane_cores, std::nullopt, true)) {
        const auto lane = static_cast<uint32_t>(core.x);
        reader.emplace_runtime_args(core, {src_buffer, bytes_per_bank, lane, lanes, dram_banks});
        tt::tt_metal::KernelDescriptor::RTArgList args;
        args.push_back(dst_buffer);
        args.push_back(bytes_per_bank);
        args.push_back(lane);
        args.push_back(lanes);
        args.push_back(dram_banks);
        if (!local) {
            args.append(handshake_args(core));
        }
        writer.emplace_runtime_args(core, args);
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

}  // namespace ttnn::experimental::prim
