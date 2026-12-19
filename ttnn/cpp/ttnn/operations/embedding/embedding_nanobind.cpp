// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "embedding_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/export_enum.hpp"
#include "ttnn/operations/embedding/embedding.hpp"

namespace ttnn::operations::embedding {

void py_module(nb::module_& mod) {
    export_enum<ttnn::prim::EmbeddingsType>(mod, "EmbeddingsType");
    const auto* const doc =
        R"doc(
        Retrieves word embeddings using input_tensor. The input_tensor is a list of indices, and the embedding matrix, and the output is the corresponding word embeddings.

        Args:
            input_tensor (ttnn.Tensor): the input indices tensor.
            weight (ttnn.Tensor): the embeddings tensor that corresponds to the indices tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `input tensor memory config`.
            output_tensor (ttnn.Tensor, optional): Preallocated output tensor. Defaults to `None`.
            padding_idx (int, optional): the padding token. Default to `None`.
            layout (ttnn.Layout, optional): the layout of the output tensor. Defaults to `None`, which uses the layout of `weight`.
            embeddings_type (ttnn.EmbeddingsType): the type of embeddings. Defaults to `ttnn._ttnn.operations.embedding.EmbeddingsType.GENERIC`.
            dtype (ttnn.DataType, optional): requested dtype for tile-layout output. With the default `None`, the
                result uses the lookup table's dtype. Tiled BFLOAT8_B weights are converted to BFLOAT16 before lookup.
                Only `ttnn.TILE_LAYOUT` output applies the requested conversion. If row-major layout is inferred from
                the weight, requesting a different dtype may raise an error. Set `layout=ttnn.TILE_LAYOUT` to convert.
            runtime_rows (bool, optional): with a TILE_LAYOUT output and an interleaved output and weight table, derive the per-core rows on device so one program serves every index length and table row count (an interleaved TILE_LAYOUT table is then converted by the native untilize the same way). Defaults to `False`.

        Returns:
            ttnn.Tensor: the output tensor of layout == layout or layout of the weights tensor.
        )doc";

    ttnn::bind_function<"embedding">(
        mod,
        doc,
        &ttnn::embedding,
        nb::arg("input_tensor").noconvert(),
        nb::arg("weight").noconvert(),
        nb::kw_only(),
        nb::arg("padding_idx") = nb::none(),
        nb::arg("layout") = nb::none(),
        nb::arg("embeddings_type").noconvert() = nb::cast(ttnn::prim::EmbeddingsType::GENERIC),
        nb::arg("dtype").noconvert() = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor").noconvert() = nb::none(),
        nb::arg("runtime_rows") = false);
}

}  // namespace ttnn::operations::embedding
