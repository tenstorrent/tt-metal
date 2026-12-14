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
        const PerCoreRoutedExpertFfnParams& operation_attributes,
        const PerCoreRoutedExpertFfnInputs& tensor_args,
        ttnn::Tensor& tensor_return_value);

    // L1 bytes free for the circular buffers: from the allocator's base up to the lowest L1 buffer alive now (the
    // model keeps L1 tensors across the call), or the whole L1. The unit size follows it, so it is part of the
    // program hash.
    static uint32_t l1_free_bytes(const PerCoreRoutedExpertFfnInputs& tensor_args);

    // Experimental kernel options, env MOE_EXPERT_OPTS (a bit mask, 0 when unset), read at program creation and part of
    // the program hash. Bit 0: per-core cycle counters (device profiler data, timing study only); the other bits are listed in
    // the program factory.
    static uint32_t experimental_options();
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
