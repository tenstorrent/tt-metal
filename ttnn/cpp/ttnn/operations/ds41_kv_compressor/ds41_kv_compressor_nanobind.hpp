// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::ds41_kv_compressor {

namespace nb = nanobind;
void bind_ds41_kv_compressor_operation(nb::module_& mod);

}  // namespace ttnn::operations::ds41_kv_compressor
