// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace nb = nanobind;
struct FlatRoutedExpertPlan;

// A plan as Python holds it (plans are shared and immutable).
struct PlanHandle {
    std::shared_ptr<const FlatRoutedExpertPlan> plan;
};

// Binds the op into ttnn.experimental.moe_block (mod is that submodule); called by ../moe_block_nanobind.cpp.
void bind_flat_routed_expert(nb::module_& mod);

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
