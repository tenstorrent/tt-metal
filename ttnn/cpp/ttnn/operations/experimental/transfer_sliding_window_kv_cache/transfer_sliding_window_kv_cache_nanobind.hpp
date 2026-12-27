// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache::detail {

namespace nb = nanobind;
void bind_transfer_sliding_window_kv_cache(nb::module_& mod);

}  // namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache::detail
