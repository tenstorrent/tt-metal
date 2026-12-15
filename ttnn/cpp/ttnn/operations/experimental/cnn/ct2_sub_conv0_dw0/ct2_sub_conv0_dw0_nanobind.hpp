// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::cnn::detail {

void bind_ct2_sub_conv0_dw0(nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::cnn::detail
