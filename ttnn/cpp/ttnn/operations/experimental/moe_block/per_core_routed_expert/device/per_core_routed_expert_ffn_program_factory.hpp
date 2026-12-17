// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "per_core_routed_expert_ffn_types.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// The reader's row words (common runtime args after its 8 buffers and num_cores core coordinates): x's rows (with
// x_tail's), the output's rows, x's own rows, x_row_index's bytes. One program serves every row count.
std::array<uint32_t, 4> expert_row_words(const PerCoreRoutedExpertFfnInputs& t);
constexpr uint32_t kExpertRowsArgBase = 8;

struct PerCoreRoutedExpertFfnProgramFactory {
    // One program on the whole compute grid; every buffer address is a common runtime arg bound to its buffer, so a
    // cache hit only patches addresses.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t, ttnn::Tensor& output);

    // L1 bytes free for the circular buffers now: from the allocator's base up to the lowest L1 buffer alive (the
    // model keeps L1 tensors across the call), or the whole L1. Checked at every launch against the program's
    // circular buffers.
    static uint32_t l1_free_bytes(const PerCoreRoutedExpertFfnInputs& tensor_args);

    // The unit (row tiles per weight pass): the largest whose circular buffers fit the L1 above the allocator's base
    // less L1_RESERVE for other ops' long-lived L1 buffers, or the L1 free now if less (a caller keeping more in L1).
    // It sets the program, so it is in the program hash (the free L1 itself is not).
    static uint32_t unit_tiles(const PerCoreRoutedExpertFfnInputs& tensor_args);

    // L1 bytes of the program's circular buffers (at unit_tiles).
    static uint32_t cb_bytes(const PerCoreRoutedExpertFfnInputs& tensor_args);
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
