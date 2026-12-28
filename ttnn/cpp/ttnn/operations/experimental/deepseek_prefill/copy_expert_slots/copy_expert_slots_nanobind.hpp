// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots::detail {

namespace nb = nanobind;

void bind_copy_expert_slots(nb::module_& mod);

}  // namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots::detail
