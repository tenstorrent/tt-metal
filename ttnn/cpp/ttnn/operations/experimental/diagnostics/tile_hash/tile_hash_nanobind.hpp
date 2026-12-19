// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::diagnostics::detail {

namespace nb = nanobind;

void bind_tile_hash(nb::module_& mod);

}  // namespace ttnn::operations::experimental::diagnostics::detail
