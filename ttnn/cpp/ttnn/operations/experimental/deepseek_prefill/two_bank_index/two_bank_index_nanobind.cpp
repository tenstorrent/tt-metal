// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/deepseek_prefill/two_bank_index/two_bank_index_nanobind.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/two_bank_index/two_bank_index.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::two_bank_index::detail {
void bind_two_bank_index(nb::module_& mod) {
    ttnn::bind_function<"prepare_two_bank_window", "ttnn.experimental.">(
        mod,
        "Prepare GLM-5.4 window rows from replicated uint32 bounds (0 <= start < end <= start + chunk) "
        "and [1,1,1,2] per-chip SP and TP offsets. Return [1,1,rows,129] packed IDs and valid lengths, "
        "plus scalar workspace start and exclusive end.",
        &ttnn::experimental::prepare_two_bank_window,
        nb::arg("start"),
        nb::arg("end"),
        nb::arg("offsets"),
        nb::kw_only(),
        nb::arg("rows"),
        nb::arg("chunk"),
        nb::arg("local"),
        nb::arg("base"));
    ttnn::bind_function<"build_two_bank_indices", "ttnn.experimental.">(
        mod,
        "Append [1,1,rows,k] causal top-k indices to prepared GLM-5.4 window rows. "
        "Each top-k row at position p must have at most p+1 entries followed by UINT32_MAX padding.",
        &ttnn::experimental::build_two_bank_indices,
        nb::arg("window_rows"),
        nb::arg("topk"));
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::two_bank_index::detail
