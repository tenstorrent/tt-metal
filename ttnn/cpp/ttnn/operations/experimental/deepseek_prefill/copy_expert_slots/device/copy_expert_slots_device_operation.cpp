// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy_expert_slots_device_operation.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

namespace {

// hops, kind, source address, destination address
constexpr uint32_t kCopyWords = 4;

}  // namespace

void CopyExpertSlotsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& copies = tensor_args.copies;
    TT_FATAL(
        copies.storage_type() == StorageType::DEVICE && copies.is_allocated(),
        "copy_expert_slots: copies must be on device");
    TT_FATAL(
        copies.dtype() == DataType::UINT32 && copies.layout() == Layout::ROW_MAJOR && !copies.is_sharded() &&
            copies.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
        "copy_expert_slots: copies must be a UINT32 row-major DRAM interleaved tensor");
    TT_FATAL(
        copies.buffer()->num_pages() == kDirections,
        "copy_expert_slots: copies must hold one page per direction, got {}",
        copies.buffer()->num_pages());
    TT_FATAL(
        copies.logical_shape()[-1] % kCopyWords == 1,
        "copy_expert_slots: a page is a count and {} words per copy, got {}",
        kCopyWords,
        copies.logical_shape()[-1]);

    auto* mesh_device = copies.device();
    const uint32_t dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    TT_FATAL(!tensor_args.slots.empty(), "copy_expert_slots: slots must give one tensor per kind");
    for (const auto& slot : tensor_args.slots) {
        TT_FATAL(
            slot.storage_type() == StorageType::DEVICE && slot.is_allocated() && slot.device() == mesh_device &&
                slot.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "copy_expert_slots: slots must be DRAM tensors on the device of copies");
        TT_FATAL(
            !slot.is_sharded() || slot.buffer()->num_cores().value() == dram_banks,
            "copy_expert_slots: a sharded slot must hold data in all {} DRAM banks, got {}",
            dram_banks,
            slot.buffer()->num_cores().value());
    }

    const uint32_t rows = mesh_device->get_view().shape()[0];
    TT_FATAL(rows > 1, "copy_expert_slots: a mesh column must hold at least two chips");
    TT_FATAL(
        rows > 2 || args.topology != ttnn::ccl::Topology::Ring,
        "copy_expert_slots: a ring needs more than two chips per column");
    const uint32_t reach = copy_expert_slots_reach(rows, 0, true, args.topology);
    TT_FATAL(
        reach <= sizeof(uint32_t),
        "copy_expert_slots: the ready word holds one byte per hop, {} hops do not fit",
        reach);
    const auto grid = mesh_device->compute_with_storage_grid_size();
    TT_FATAL(
        args.num_links >= 1 && kDirections * args.num_links <= grid.x,
        "copy_expert_slots: {} links per direction do not fit one core row of {}",
        args.num_links,
        grid.x);
}

CopyExpertSlotsDeviceOperation::spec_return_value_t CopyExpertSlotsDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    return tensor_args.copies.tensor_spec();
}

CopyExpertSlotsDeviceOperation::topology_return_value_t CopyExpertSlotsDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    return {tensor_args.copies.tensor_topology()};
}

CopyExpertSlotsDeviceOperation::tensor_return_value_t CopyExpertSlotsDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    return tensor_args.copies;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor copy_expert_slots(
    const Tensor& copies,
    const std::vector<Tensor>& slots,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology) {
    using OperationType = ttnn::experimental::prim::CopyExpertSlotsDeviceOperation;
    auto operation_attributes = OperationType::operation_attributes_t{
        .num_links = num_links,
        .topology = topology,
        .ready_semaphore_address = static_cast<uint32_t>(ready_semaphore.address()),
        .done_semaphore_address = static_cast<uint32_t>(done_semaphore.address())};
    auto tensor_args = OperationType::tensor_args_t{.copies = copies, .slots = slots};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
