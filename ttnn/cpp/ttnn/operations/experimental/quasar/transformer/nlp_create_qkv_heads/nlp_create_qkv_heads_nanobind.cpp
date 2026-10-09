// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "nlp_create_qkv_heads_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp"

namespace ttnn::operations::experimental::quasar::detail {

void bind_nlp_create_qkv_heads(nb::module_& mod) {
    ttnn::bind_function<"nlp_create_qkv_heads", "ttnn.experimental.quasar.">(
        mod,
        R"doc(
            Shuffles [1, 1, S, (num_heads + 2 * num_kv_heads) * head_dim] fused qkv matrix into Q, K and V heads with
            shape [1, num_heads, S, head_dim]. With ``num_kv_heads=0`` only Q is produced and K, V have 0 heads.

            Quasar port: TILE BFLOAT16 interleaved (L1 or DRAM) input and output only; rank-3 [1, S, C] input is
            treated as [1, 1, S, C]. ``num_kv_heads`` must be None, ``num_heads`` or 0; ``input_kv``, ``kv_tied`` and
            ``transpose_k_heads=True`` are not supported.
        )doc",
        &ttnn::operations::experimental::quasar::nlp_create_qkv_heads,
        nb::arg("input").noconvert(),
        nb::arg("input_kv").noconvert() = nb::none(),
        nb::kw_only(),
        nb::arg("num_heads").noconvert(),
        nb::arg("num_kv_heads").noconvert() = nb::none(),
        nb::arg("transpose_k_heads").noconvert() = true,
        nb::arg("kv_tied").noconvert() = false,
        nb::arg("memory_config").noconvert() = nb::none());
}

}  // namespace ttnn::operations::experimental::quasar::detail
