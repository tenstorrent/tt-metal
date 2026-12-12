// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::ozaki_matmul::detail {

namespace nb = nanobind;
void bind_ozaki_matmul(nb::module_& mod);

}  // namespace ttnn::operations::experimental::ozaki_matmul::detail
