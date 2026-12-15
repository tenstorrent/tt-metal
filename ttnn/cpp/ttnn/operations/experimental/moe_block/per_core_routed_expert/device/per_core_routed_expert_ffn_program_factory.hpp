// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "per_core_routed_expert_ffn_types.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// The experts beside a consumer of their output in the same program (moe_routed_combine_reduce_scatter with experts):
// the experts on the cores [0, grid.x) x [0, grid.y) and, when every expert core has written its last output row,
// one increment of program semaphore `semaphore` on each of `cores` (NoC x | y << 16).
struct ExpertConsumerSignal {
    CoreCoord grid;
    uint32_t semaphore = 0;
    std::vector<uint32_t> cores;
};

struct PerCoreRoutedExpertFfnProgramFactory {
    // One program on the whole compute grid; every buffer address is a common runtime arg bound to its buffer, so a
    // cache hit only patches addresses.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PerCoreRoutedExpertFfnParams& operation_attributes,
        const PerCoreRoutedExpertFfnInputs& tensor_args,
        ttnn::Tensor& tensor_return_value);

    // The same on part of the grid, signalling a consumer (see ExpertConsumerSignal).
    static tt::tt_metal::ProgramDescriptor create_descriptor_beside(
        const PerCoreRoutedExpertFfnParams& operation_attributes,
        const PerCoreRoutedExpertFfnInputs& tensor_args,
        ttnn::Tensor& tensor_return_value,
        const std::optional<ExpertConsumerSignal>& consumer);

    // L1 bytes free for the circular buffers: from the allocator's base up to the lowest L1 buffer alive now (the
    // model keeps L1 tensors across the call), or the whole L1. The unit size follows it, so it is part of the
    // program hash.
    static uint32_t l1_free_bytes(const PerCoreRoutedExpertFfnInputs& tensor_args);
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
