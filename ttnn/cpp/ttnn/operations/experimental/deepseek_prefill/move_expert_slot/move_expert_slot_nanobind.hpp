// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot::detail {

namespace nb = nanobind;

void bind_move_expert_slot(nb::module_& mod);

}  // namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot::detail
