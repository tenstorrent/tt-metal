// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::swa_halo_attention {

namespace nb = nanobind;
void bind_swa_halo_attention_operation(nb::module_& mod);

}  // namespace ttnn::operations::swa_halo_attention
