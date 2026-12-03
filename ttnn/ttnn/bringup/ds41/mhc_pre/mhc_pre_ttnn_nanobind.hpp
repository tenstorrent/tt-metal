// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn::detail {
namespace nb = nanobind;
void bind_mhc_pre_ttnn(nb::module_& mod);
}  // namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn::detail
