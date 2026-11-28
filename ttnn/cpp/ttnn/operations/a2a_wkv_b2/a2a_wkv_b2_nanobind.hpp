// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

namespace nb = nanobind;
void bind_a2a_wkv_b2_operation(nb::module_& mod);

}  // namespace ttnn::operations::a2a_wkv_b2
