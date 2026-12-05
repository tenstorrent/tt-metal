// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nanobind/nanobind.h>

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_per_core_routed_expert_ffn(::nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
