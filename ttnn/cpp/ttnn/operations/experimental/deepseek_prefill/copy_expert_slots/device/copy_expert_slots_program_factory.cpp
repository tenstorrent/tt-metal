// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Copies any number of expert slots between the chips of each mesh column at once, raw per DRAM bank.
//
// Every chip runs the same cached program. Lane (d, h), core (d * num_links + h, 0), sends over fabric link h toward
// the next chip (d = 0) or the previous one (d = 1) of its column, and owns banks h, h + num_links, ... of every
// copy. What to copy is data: page d of this chip's shard of `copies` lists the copies direction d sends, as
// [count, then (hops, kind, src address, dst address) per copy]. `slots[kind]` gives a kind's bytes per bank.
// Sources must not be written, and no slot may be written twice, in one launch: copies have no order.
//
// Handshake, on two caller-owned GlobalSemaphores on the lane cores, with chips up to `ahead` hops away:
//   1. A chip's program starts only after every earlier program on it ended, so its slots are free. Each lane then
//      adds 1 to byte (hops - 1) of the READY word of the opposite lane of each chip ahead of it.
//   2. A lane sends its first packet to the chip `hops` ahead only after byte (hops - 1) of its own READY word is set.
//   3. After its last copy a lane adds 1 to the DONE word of the same lane of each chip ahead, with a flushing
//      atomic that lands after every data packet of the connection.
//   4. A lane ends once all chips behind it are done; later programs on its chip see whole copies.
// Both words are subtracted, not cleared: a peer may already signal its next launch.
//
// NoCs: the reader reads DRAM on NOC_0 and the writer feeds the fabric on NOC_1 (the reader/writer defaults). Fabric
// routers deliver every incoming packet into the chip's DRAM on NOC_1, so the reader's DRAM reads must stay off it.

#include "copy_expert_slots_program_factory.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::experimental::prim {

namespace {

constexpr auto kReaderKernel =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/copy_expert_slots/device/kernels/"
    "reader_copy_expert_slots.cpp";
constexpr auto kWriterKernel =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/copy_expert_slots/device/kernels/"
    "writer_copy_expert_slots.cpp";
constexpr uint32_t kListCb = tt::CBIndex::c_0;
constexpr uint32_t kStageCb = tt::CBIndex::c_1;
constexpr uint32_t kChunksPerBatch = 8;
constexpr uint32_t kStageBatches = 2;
constexpr int32_t kColumnDim = 0;

}  // namespace

uint32_t copy_expert_slots_reach(uint32_t rows, uint32_t row, bool forward, ttnn::ccl::Topology topology) {
    if (topology == ttnn::ccl::Topology::Ring) {
        return rows / 2;
    }
    return forward ? rows - 1 - row : row;
}

tt::tt_metal::ProgramDescriptor CopyExpertSlotsProgramFactory::create_descriptor(
    const CopyExpertSlotsParams& operation_attributes,
    const CopyExpertSlotsInputs& tensor_args,
    Tensor& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& coord = mesh_dispatch_coordinate.value();
    const auto& copies = tensor_args.copies;
    auto* mesh_device = copies.device();
    const auto& shape = mesh_device->get_view().shape();
    const auto topology = operation_attributes.topology;
    const uint32_t num_links = operation_attributes.num_links;
    const uint32_t lanes = kDirections * num_links;
    const uint32_t dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const uint32_t list_bytes = copies.buffer()->aligned_page_size();
    const uint32_t chunk_bytes = tt::round_down(
        static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes()),
        tt::tt_metal::hal::get_dram_alignment());
    const tt::tt_metal::CoreRangeSet lane_cores(
        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord(0, 0), tt::tt_metal::CoreCoord(lanes - 1, 0)));

    tt::tt_metal::ProgramDescriptor desc;
    auto add_cb = [&](uint32_t index, uint32_t pages, uint32_t page_bytes) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = pages * page_bytes,
            .core_ranges = lane_cores,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index),
                .data_format = tt::DataFormat::RawUInt32,
                .page_size = page_bytes,
            }}},
        });
    };
    add_cb(kListCb, 1, list_bytes);
    add_cb(kStageCb, kStageBatches * kChunksPerBatch, chunk_bytes);

    std::vector<uint32_t> compile_args = {
        kListCb, kStageCb, chunk_bytes, kChunksPerBatch, list_bytes, static_cast<uint32_t>(tensor_args.slots.size())};
    for (const auto& slot : tensor_args.slots) {
        compile_args.push_back(slot.buffer()->aligned_size_per_bank());
    }

    tt::tt_metal::KernelDescriptor writer;
    writer.kernel_source = kWriterKernel;
    writer.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = lane_cores;
    writer.compile_time_args = compile_args;
    writer.config = tt::tt_metal::WriterConfigDescriptor{};

    tt::tt_metal::TensorAccessorArgs(*copies.buffer()).append_to(compile_args);
    tt::tt_metal::KernelDescriptor reader;
    reader.kernel_source = kReaderKernel;
    reader.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = lane_cores;
    reader.compile_time_args = compile_args;
    reader.config = tt::tt_metal::ReaderConfigDescriptor{};

    const auto boundary = topology == ttnn::ccl::Topology::Ring ? ttnn::MeshCoordinate::BoundaryMode::WRAP
                                                                : ttnn::MeshCoordinate::BoundaryMode::NONE;
    for (uint32_t direction = 0; direction < kDirections; ++direction) {
        const bool forward = direction == 0;
        const uint32_t ahead = copy_expert_slots_reach(shape[kColumnDim], coord[kColumnDim], forward, topology);
        const uint32_t behind = copy_expert_slots_reach(shape[kColumnDim], coord[kColumnDim], !forward, topology);
        for (uint32_t link = 0; link < num_links; ++link) {
            const tt::tt_metal::CoreCoord core(direction * num_links + link, 0);
            const tt::tt_metal::CoreCoord opposite((1 - direction) * num_links + link, 0);
            const auto noc_core = mesh_device->worker_core_from_logical_core(core);
            const auto noc_opposite = mesh_device->worker_core_from_logical_core(opposite);
            reader.emplace_runtime_args(core, {copies.buffer(), direction, link, num_links, dram_banks});

            std::vector<uint32_t> args = {
                link,
                num_links,
                dram_banks,
                operation_attributes.ready_semaphore_address,
                operation_attributes.done_semaphore_address,
                ahead,
                behind,
                static_cast<uint32_t>(noc_core.y),
                static_cast<uint32_t>(noc_core.x),
                static_cast<uint32_t>(noc_opposite.x)};
            if (ahead > 0) {
                const auto next = coord.get_neighbor(shape, forward ? 1 : -1, kColumnDim, boundary).value();
                const auto this_node = mesh_device->get_fabric_node_id(coord);
                const auto next_node = mesh_device->get_fabric_node_id(next);
                const auto links = tt::tt_fabric::get_forwarding_link_indices(*mesh_device, this_node, next_node);
                TT_FATAL(
                    links.size() >= num_links,
                    "copy_expert_slots: {} links requested, {} from {} to {}",
                    num_links,
                    links.size(),
                    coord,
                    next);
                tt::tt_fabric::append_fabric_connection_rt_args(
                    *mesh_device, this_node, next_node, links[link], desc, core, args);
            }
            tt::tt_metal::KernelDescriptor::RTArgList writer_args;
            writer_args.append(args);
            writer.emplace_runtime_args(core, writer_args);
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    return desc;
}

}  // namespace ttnn::experimental::prim
