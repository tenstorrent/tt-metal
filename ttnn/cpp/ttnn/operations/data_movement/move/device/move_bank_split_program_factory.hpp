// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/distributed/types.hpp"
#include "move_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// CBs are placed from the L1 allocator base up and must end at or below this address: the lowest live L1 buffer,
// including the output, or the move's L1 input if that is lower. The input is already deallocated, so neither the
// allocator nor the program's CB validation keeps CBs off it.
uint32_t move_l1_cb_limit(const Tensor& input, const Tensor& output);

// Size of each CB page the bank-split kernel stages pages through.
uint32_t move_bank_split_staging_page_size(const Tensor& input, const Tensor& output);

// How many pages the bank-split kernel reads before writing them back: as many as fit below move_l1_cb_limit, capped.
// At least 1, even if that page doesn't fit; validate_move_bank_split_staging then raises.
uint32_t move_bank_split_pages_per_batch(const Tensor& input, const Tensor& output);

// Raises if the bank-split staging CB of pages_per_batch pages would reach the move's L1 input or another L1 buffer.
void validate_move_bank_split_staging(const Tensor& input, const Tensor& output, uint32_t pages_per_batch);

// Program factory for MULTI_CORE_BANK_SPLIT strategy: each core copies every page of the banks it owns.
struct MoveBankSplitProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MoveOperationAttributes& operation_attributes,
        const MoveTensorArgs& tensor_args,
        Tensor& tensor_return_value);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const MoveOperationAttributes& operation_attributes,
        const MoveTensorArgs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
