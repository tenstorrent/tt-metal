// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::cnn::detail {

void bind_ct2_dw_conv1d(nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::cnn::detail
