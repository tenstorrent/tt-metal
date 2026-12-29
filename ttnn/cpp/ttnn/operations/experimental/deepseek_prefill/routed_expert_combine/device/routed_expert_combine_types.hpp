// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>
#include <vector>

#include "ttnn/operations/experimental/deepseek_prefill/combine/device/combine_types.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

struct RoutedExpertCombineParams {
    unified_routed_expert_ffn::UnifiedRoutedExpertFfnParams experts;
    combine::CombineParams combine;

    static constexpr auto attribute_names = std::tuple_cat(
        unified_routed_expert_ffn::UnifiedRoutedExpertFfnParams::attribute_names,
        combine::CombineParams::attribute_names);
    auto attribute_values() const { return std::tuple_cat(experts.attribute_values(), combine.attribute_values()); }
};

struct RoutedExpertCombineInputs {
    // Its output is combine's dispatched buffer.
    unified_routed_expert_ffn::UnifiedRoutedExpertFfnInputs experts;
    Tensor dispatched_metadata;
    std::vector<Tensor> norm_scales;
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine
