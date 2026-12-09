// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::aten_batch_norm {

namespace nb = nanobind;
void bind_aten_batch_norm_operation(nb::module_& mod);

}  // namespace ttnn::operations::aten_batch_norm
