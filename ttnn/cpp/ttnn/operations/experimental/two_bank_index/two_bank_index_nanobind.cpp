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
        "Return packed [128 window IDs, valid length] rows and the active KV write start and exclusive end.",
        &ttnn::experimental::prepare_two_bank_window,
        nb::arg("start"),
        nb::arg("end"),
        nb::arg("offsets"),
        nb::kw_only(),
        nb::arg("rows"),
        nb::arg("chunk"),
        nb::arg("local"),
        nb::arg("base"),
        nb::arg("window"));
    ttnn::bind_function<"build_two_bank_indices", "ttnn.experimental.">(
        mod,
        "Merge prepared GLM-5.4 window rows and causal top-k indices with UINT32_MAX sentinel tails.",
        &ttnn::experimental::build_two_bank_indices,
        nb::arg("window_rows"),
        nb::arg("topk"));
}
}  // namespace ttnn::operations::experimental::two_bank_index::detail
