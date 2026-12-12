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
    // x_row_index given: output row r reads x row x_row_index[r]; otherwise output row r reads x row r.
    bool x_indexed = false;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    // The hidden columns [hidden_offset, hidden_offset + hidden_size) the op runs: the whole hidden size, or a slice
    // whose output is a partial row (the slices' outputs sum to the full one; the activation is per hidden column).
    uint32_t hidden_offset = 0;
    uint32_t hidden_size = 0;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "max_rows_per_expert", "activation", "x_indexed", "math_fidelity", "hidden_offset", "hidden_size");
    auto attribute_values() const {
        return std::forward_as_tuple(
            max_rows_per_expert, activation, x_indexed, math_fidelity, hidden_offset, hidden_size);
    }
};

// x [rows, d] ROW_MAJOR bf16, or moe_pack_rows's TILE packing of such rows: the rows the experts read (as the
// transport left them).
// gate_proj / up_proj [E, d, H] and down_proj [E, H, d] TILE: local expert e's weights at index e. Any memory
// config a TensorAccessor reads (DRAM interleaved, DRAM or L1 sharded): a caller may keep slices resident.
// counts / expert_region_offsets [G] (or [1, G]) UINT32 ROW_MAJOR over global experts, global_expert_idx_table [>= E]
// UINT32 ROW_MAJOR: local expert e is global expert idx[e]; its rows are output rows offsets[g] ...
// offsets[g] + min(counts[g], max_rows_per_expert) - 1.
// output [out_rows, d] ROW_MAJOR bf16: only the rows of routed (expert, row) pairs are written.
struct PerCoreRoutedExpertFfnInputs {
    Tensor x;
    Tensor gate_proj;
    Tensor up_proj;
    Tensor down_proj;
    Tensor counts;
    Tensor global_expert_idx_table;
    Tensor expert_region_offsets;
    Tensor output;
    std::optional<Tensor> x_row_index;
    // x's rows past x's own: rows [x rows, x rows + x_tail rows) read from x_tail (same layout), e.g. the second part
    // of x gathered by a separate transport.
    std::optional<Tensor> x_tail;
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
