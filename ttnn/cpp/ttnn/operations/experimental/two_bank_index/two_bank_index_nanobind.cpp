// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "two_bank_index_nanobind.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include "ttnn-nanobind/bind_function.hpp"
#include "two_bank_index.hpp"

namespace ttnn::operations::experimental::two_bank_index::detail {
void bind_two_bank_index(nb::module_& mod) {
    ttnn::bind_function<"prepare_two_bank_window", "ttnn.experimental.">(
        mod,
        "Prepare the sliding window in source and return the compaction permutation and active write bounds.",
        &ttnn::experimental::prepare_two_bank_window,
        nb::arg("start"),
        nb::arg("end"),
        nb::arg("offsets"),
        nb::arg("source"),
        nb::kw_only(),
        nb::arg("chunk"),
        nb::arg("local"),
        nb::arg("base"),
        nb::arg("window"));
}
}  // namespace ttnn::operations::experimental::two_bank_index::detail
