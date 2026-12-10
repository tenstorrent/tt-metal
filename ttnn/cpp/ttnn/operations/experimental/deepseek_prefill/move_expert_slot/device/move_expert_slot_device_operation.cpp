// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_expert_slot_device_operation.hpp"

#include <climits>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

void MoveExpertSlotDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& src = tensor_args.src;
    const auto& dst = tensor_args.dst;
    TT_FATAL(
        src.storage_type() == StorageType::DEVICE && dst.storage_type() == StorageType::DEVICE,
        "move_expert_slot: src and dst must be on device");
    TT_FATAL(src.is_allocated() && dst.is_allocated(), "move_expert_slot: src and dst must be allocated");
    auto* mesh_device = src.device();
    TT_FATAL(dst.device() == mesh_device, "move_expert_slot: src and dst must share one mesh device");
    TT_FATAL(
        src.tensor_spec() == dst.tensor_spec(),
        "move_expert_slot: src spec {} must equal dst spec {}",
        src.tensor_spec(),
        dst.tensor_spec());
    TT_FATAL(src.buffer() != dst.buffer(), "move_expert_slot: src and dst must be different buffers");
    TT_FATAL(
        src.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
        "move_expert_slot: only DRAM tensors are supported");
    const uint32_t dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    if (src.is_sharded()) {
        TT_FATAL(
            src.buffer()->num_cores().value() == dram_banks,
            "move_expert_slot: a sharded tensor must hold data in all {} DRAM banks, got {}",
            dram_banks,
            src.buffer()->num_cores().value());
    }

    const auto& view = mesh_device->get_view();
    const auto& src_coord = args.src_coord;
    const auto& dst_coord = args.dst_coord;
    TT_FATAL(
        view.contains(src_coord) && view.contains(dst_coord),
        "move_expert_slot: coordinates {} and {} must lie in the mesh",
        src_coord,
        dst_coord);
    TT_FATAL(
        src_coord[0] == dst_coord[0] || src_coord[1] == dst_coord[1],
        "move_expert_slot: {} and {} must share a row or a column (1D fabric)",
        src_coord,
        dst_coord);
    TT_FATAL(
        src_coord == dst_coord || view.shape().mesh_size() <= sizeof(uint32_t) * CHAR_BIT,
        "move_expert_slot: the ready word holds one bit per chip, at most 32 chips");
    const auto grid = mesh_device->compute_with_storage_grid_size();
    TT_FATAL(
        args.num_links >= 1 && args.num_links <= grid.x,
        "move_expert_slot: num_links {} must be in [1, {}]",
        args.num_links,
        grid.x);
    TT_FATAL(dram_banks <= grid.x, "move_expert_slot: one core row must hold a core per DRAM bank");
}

MoveExpertSlotDeviceOperation::spec_return_value_t MoveExpertSlotDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    return tensor_args.dst.tensor_spec();
}

MoveExpertSlotDeviceOperation::topology_return_value_t MoveExpertSlotDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    return {tensor_args.dst.tensor_topology()};
}

MoveExpertSlotDeviceOperation::tensor_return_value_t MoveExpertSlotDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    return tensor_args.dst;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor move_expert_slot(
    const Tensor& src,
    const Tensor& dst,
    const ttnn::MeshCoordinate& src_coord,
    const ttnn::MeshCoordinate& dst_coord,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links) {
    using OperationType = ttnn::experimental::prim::MoveExpertSlotDeviceOperation;
    auto operation_attributes = OperationType::operation_attributes_t{
        .src_coord = src_coord,
        .dst_coord = dst_coord,
        .num_links = num_links,
        .ready_semaphore_address = static_cast<uint32_t>(ready_semaphore.address()),
        .done_semaphore_address = static_cast<uint32_t>(done_semaphore.address())};
    auto tensor_args = OperationType::tensor_args_t{.src = src, .dst = dst};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
