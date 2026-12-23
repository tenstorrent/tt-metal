// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

void bind_matmul_reduce_scatter_operation(nanobind::module_& mod);

}  // namespace ttnn::operations::matmul_reduce_scatter
