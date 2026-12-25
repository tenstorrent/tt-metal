// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::noc_test {
namespace nb = nanobind;

// ttnn._ttnn.noc_test: bindings of tt_metal/api/internal/ethernet_cores.hpp and noc_test_endpoints.hpp for the NOC
// data integrity tests (tests/didt/test_noc_integrity.py). Internal, for those tests only; not part of the ttnn API.
void py_module(nb::module_& mod);

}  // namespace ttnn::noc_test
