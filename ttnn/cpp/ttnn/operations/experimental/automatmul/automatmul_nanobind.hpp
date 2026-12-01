// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nanobind/nanobind.h>

namespace ttnn::operations::experimental::automatmul::detail {

void bind_automatmul(nanobind::module_& mod);

}  // namespace ttnn::operations::experimental::automatmul::detail
