// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nanobind/nanobind.h>

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// The per-core MoE ops as ttnn.experimental.moe_block.* (moe_block_nanobind.cpp binds them).
void bind_per_core_routed_expert(::nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::operations::experimental::deepseek_prefill::detail {

// The same ops under their earlier names, ttnn.experimental.deepseek_prefill.* (kept for their callers).
void bind_per_core_routed_expert_ffn(::nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
