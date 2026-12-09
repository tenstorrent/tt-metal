// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::aten_typecast {

namespace nb = nanobind;
void bind_aten_typecast_operation(nb::module_& mod);

}  // namespace ttnn::operations::aten_typecast
