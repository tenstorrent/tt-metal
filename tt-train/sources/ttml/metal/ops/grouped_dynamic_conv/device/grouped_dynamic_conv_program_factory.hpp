// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <vector>

#include "grouped_dynamic_conv_device_operation_types.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::grouped_dynamic_conv::device {

// One circular buffer of a mode's program.
struct CbSpec {
    uint32_t index;
    tt::DataFormat format;
    uint32_t tiles;
};

// The circular buffers a mode's program allocates on each of its cores. The factory builds exactly these, and the L1
// checks sum them (cb_bytes), so the checks and the plan cannot drift apart.
std::vector<CbSpec> cb_plan(GroupedDynamicConvMode mode, uint32_t kernel_size, uint32_t group_size);
uint64_t cb_bytes(GroupedDynamicConvMode mode, uint32_t kernel_size, uint32_t group_size);

// Buffer addresses are the only per-call runtime state, so the framework re-patches them on a cache hit (no override).
struct GroupedDynamicConvProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);
};

}  // namespace ttml::metal::ops::grouped_dynamic_conv::device
