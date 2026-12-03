// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::moe_block {

namespace nb = nanobind;
// Config structs, shared host math and MoEBlockResources into the moe_block submodule
// (ttnn._ttnn.operations.bringup.ds41.moe_block; the ops are also registered as ttnn.bringup.ds41.moe_block.<op>).
void bind_common(nb::module_& mod);

}  // namespace ttnn::operations::bringup::ds41::moe_block
