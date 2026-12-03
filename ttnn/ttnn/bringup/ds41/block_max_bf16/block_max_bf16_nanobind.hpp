// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::block_max_bf16 {

namespace nb = nanobind;
void bind_block_max_bf16_operation(nb::module_& mod);

}  // namespace ttnn::operations::bringup::ds41::block_max_bf16
