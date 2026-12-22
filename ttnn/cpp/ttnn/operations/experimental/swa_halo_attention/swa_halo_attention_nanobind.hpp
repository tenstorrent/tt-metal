// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::swa_halo_attention::detail {

void bind_swa_halo_attention(nb::module_& mod);

}  // namespace ttnn::operations::experimental::swa_halo_attention::detail
