// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::unpack_fp8_rows {

namespace nb = nanobind;
void bind_unpack_fp8_rows_operation(nb::module_& mod);

}  // namespace ttnn::operations::bringup::ds41::unpack_fp8_rows
