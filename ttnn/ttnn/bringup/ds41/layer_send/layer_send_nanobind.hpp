// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::layer_send {

namespace nb = nanobind;
void bind_layer_send_operation(nb::module_& mod);

}  // namespace ttnn::operations::bringup::ds41::layer_send
