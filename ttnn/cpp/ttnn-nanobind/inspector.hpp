// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::inspector {

namespace nb = nanobind;
void bind_inspector_api(nb::module_& mod);

}  // namespace ttnn::inspector
