// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "nlp_concat_heads_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/nlp_concat_heads.hpp"

namespace ttnn::operations::experimental::quasar::detail {

void bind_nlp_concat_heads(nb::module_& mod) {
    ttnn::bind_function<"nlp_concat_heads", "ttnn.experimental.quasar.">(
        mod,
        R"doc(
            Shuffles [1, num_heads, S, head_dim] tensor into tensor with shape [1, 1, S, num_heads * head_dim].

            Quasar port: TILE BFLOAT16 interleaved (L1 or DRAM) input and output only.
        )doc",
        &ttnn::operations::experimental::quasar::nlp_concat_heads,
        nb::arg("input_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::quasar::detail
