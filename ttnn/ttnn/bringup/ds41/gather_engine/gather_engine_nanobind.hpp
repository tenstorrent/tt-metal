// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::bringup::ds41::gather_engine {

namespace nb = nanobind;
void bind_gather_engine(nb::module_& mod);

}  // namespace ttnn::operations::bringup::ds41::gather_engine
