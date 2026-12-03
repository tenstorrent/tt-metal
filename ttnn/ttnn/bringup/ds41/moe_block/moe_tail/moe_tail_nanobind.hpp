// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::moe_block::moe_tail {

namespace nb = nanobind;
// Binds the op into ttnn.bringup.ds41.moe_block (mod is that submodule); called by ../moe_block_nanobind.cpp.
void bind_moe_tail(nb::module_& python_module);

}  // namespace ttnn::operations::bringup::ds41::moe_block::moe_tail
