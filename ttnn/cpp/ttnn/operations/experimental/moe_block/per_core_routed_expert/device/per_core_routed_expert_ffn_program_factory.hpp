// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "per_core_routed_expert_ffn_types.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// What the per-core experts' circular buffers take a core.
struct PerCoreExpertShape {
    uint32_t num_experts = 0, num_global_experts = 0, d_tiles = 0, hidden_tiles = 0, block_tiles = 0;
    uint32_t weight_tile_bytes = 0, max_tiles_per_expert = 0, num_cores = 0;
    uint64_t footprint(uint32_t unit_tiles) const;   // bytes a core at unit_tiles row tiles a unit
    uint32_t fit_unit_tiles(uint64_t budget) const;  // the most row tiles a unit (<= 12) that fit budget (0: none)
};

// The kernels and CBs on a core list (routed_experts_combine's per-core backend): CBs in `arena` from offset 0, the
// output handed to the combine (combine_handoff; tensors' output = the hand-off table). The address args are per-core
// args holding 0 (the caller patches them): reader 0..6 x, counts, global ids, regions, gate, up, row index, then the
// core's index in the deal; writer 0 down, 1 the writer index, then the report block (expert_handoff.hpp).
struct PerCoreExpertFragment {
    std::vector<tt::tt_metal::CoreCoord> cores;
    uint32_t unit_tiles = 0;
    const tt::tt_metal::Buffer* arena = nullptr;
};
inline constexpr uint32_t kPerCoreReaderArgs = 8, kPerCoreWriterReportArg = 2;
struct PerCoreExpertKernels {
    uint32_t reader = 0, writer = 0, compute = 0;
};
PerCoreExpertKernels add_per_core_expert_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const PerCoreRoutedExpertFfnParams& op,
    const PerCoreRoutedExpertFfnInputs& t,
    const std::optional<PerCoreExpertFragment>& fragment);

struct PerCoreRoutedExpertFfnProgramFactory {
    // One program on the whole compute grid; every buffer address is a common runtime arg bound to its buffer, so a
    // cache hit only patches addresses.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PerCoreRoutedExpertFfnParams& operation_attributes,
        const PerCoreRoutedExpertFfnInputs& tensor_args,
        ttnn::Tensor& tensor_return_value);
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
