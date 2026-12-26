// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nanobind/nanobind.h>

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// The per-core MoE ops as ttnn.experimental.moe_block.* (bound from experimental_nanobind.cpp, after the
// RoutedExpertActivation enum).
void bind_per_core_routed_expert(::nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
