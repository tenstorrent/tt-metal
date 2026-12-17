// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "move_expert_slot_device_operation_types.hpp"
#include "move_expert_slot_program_factory.hpp"

namespace ttnn::experimental::prim {

struct MoveExpertSlotDeviceOperation {
    using operation_attributes_t = MoveExpertSlotParams;
    using tensor_args_t = MoveExpertSlotInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<MoveExpertSlotProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {
Tensor move_expert_slot(
    const Tensor& src,
    const Tensor& dst,
    const ttnn::MeshCoordinate& src_coord,
    const ttnn::MeshCoordinate& dst_coord,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links);
}  // namespace ttnn::prim
