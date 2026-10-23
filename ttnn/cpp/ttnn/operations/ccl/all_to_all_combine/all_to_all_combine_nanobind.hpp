// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::ccl {
namespace nb = nanobind;
void bind_all_to_all_combine(nb::module_& mod);
void bind_all_to_all_combine_untilize(nb::module_& mod);

}  // namespace ttnn::operations::ccl
