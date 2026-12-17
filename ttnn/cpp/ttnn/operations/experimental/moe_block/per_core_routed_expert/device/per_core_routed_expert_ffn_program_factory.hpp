// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "per_core_routed_expert_ffn_types.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

struct PerCoreRoutedExpertFfnProgramFactory {
    // One program on the whole compute grid; every buffer address is a common runtime arg bound to its buffer, so a
    // cache hit only patches addresses.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t, ttnn::Tensor& output);

    // L1 bytes free for the circular buffers now: from the allocator's base up to the lowest L1 buffer alive (the
    // model keeps L1 tensors across the call), or the whole L1. Checked at every launch against the program's
    // circular buffers.
    static uint32_t l1_free_bytes(const PerCoreRoutedExpertFfnInputs& tensor_args);

    // The unit (row tiles per weight pass): the largest whose circular buffers fit the budget (op.l1_budget, at most
    // the L1 above the allocator's base less L1_RESERVE). It sets the program, so it is in the program hash.
    static uint32_t unit_tiles(const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& tensor_args);

    // L1 bytes of the program's circular buffers (at unit_tiles).
    static uint32_t cb_bytes(const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& tensor_args);
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
