// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

using deepseek_prefill::unified_routed_expert_ffn::RoutedExpertActivation;

struct PerCoreRoutedExpertFfnParams {
    // Rows of one expert the op reads at most (counts above it are clipped): the region size of each expert.
    uint32_t max_rows_per_expert = 0;
    RoutedExpertActivation activation = RoutedExpertActivation::SwiGluOai;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    // L1 bytes per core the circular buffers may take, the caller's (0: the pinned budget, the L1 above the
    // allocator's base less L1_RESERVE); at most the pinned budget. It sets the unit size, so the program; checked
    // against the L1 free at every launch. The allocator's live state never enters the plan.
    uint32_t l1_budget = 0;
    // SwiGluOai only: the activation's reciprocal without its Newton step (the SFPU estimate as is), a lower-precision
    // option for low-precision configurations; changes the outputs.
    bool approx_activation = false;

    static constexpr auto attribute_names =
        std::forward_as_tuple("max_rows_per_expert", "activation", "math_fidelity", "l1_budget", "approx_activation");
    auto attribute_values() const {
        return std::forward_as_tuple(max_rows_per_expert, activation, math_fidelity, l1_budget, approx_activation);
    }
};

// x: moe_pack_rows's TILE packing of the rows the experts read (as the transport left them).
// gate_proj / up_proj blocked [E, H / B, d, B] and down_proj [E, H, d] TILE: local expert e's weights at index e. Any
// memory config a TensorAccessor reads (DRAM interleaved, DRAM or L1 sharded): a caller may keep slices resident.
// counts / expert_region_offsets [G] (or [1, G]) UINT32 ROW_MAJOR over global experts, global_expert_idx_table [>= E]
// UINT32 ROW_MAJOR: local expert e is global expert idx[e]; its rows are output rows offsets[g] ...
// offsets[g] + min(counts[g], max_rows_per_expert) - 1; output row r reads x row x_row_index[r].
// The output, [x_row_index entries, d] ROW_MAJOR bf16: only the rows of routed (expert, row) pairs are written.
struct PerCoreRoutedExpertFfnInputs {
    Tensor x;
    Tensor gate_proj;
    Tensor up_proj;
    Tensor down_proj;
    Tensor counts;
    Tensor global_expert_idx_table;
    Tensor expert_region_offsets;
    Tensor x_row_index;
    // x's rows past x's own: rows [x rows, x rows + x_tail rows) read from x_tail (same layout), e.g. the second part
    // of x gathered by a separate transport.
    std::optional<Tensor> x_tail;
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
