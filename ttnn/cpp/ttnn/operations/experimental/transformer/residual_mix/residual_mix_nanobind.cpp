// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "residual_mix_nanobind.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "residual_mix.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::transformer {

void bind_residual_mix(nb::module_& mod) {
    ttnn::bind_function<"residual_mix", "ttnn.experimental.">(
        mod,
        R"doc(
            Mix three residual streams on Blackhole with FP32 accumulation and a single BF16 rounding.

            With no update, return a list containing the weighted sum of the three streams.
            Pass a second triple of coefficients to return two sums in one pass.
            With an update, return one tensor with all three streams updated independently.
            Stream i becomes coefficients[i] * streams[:, i] + second_coefficients[i] * update.

            Args:
                streams (ttnn.Tensor): Unpadded tiled BF16 [1, 3, T, D] in interleaved DRAM or L1.
                coefficients (sequence of float): Three weights, one per stream.

            Keyword Args:
                second_coefficients (sequence of float, optional): Second sum or update weights.
                update (ttnn.Tensor, optional): Tiled BF16 [1, 1, T, D] in interleaved DRAM or L1.
                memory_config (ttnn.MemoryConfig, optional): Interleaved output, DRAM by default.
                read_coefficients (sequence of float, optional): With an update, also return the weighted
                    sum of the updated BF16 streams in interleaved L1.
        )doc",
        &ttnn::experimental::residual_mix,
        nb::arg("streams"),
        nb::arg("coefficients"),
        nb::kw_only(),
        nb::arg("second_coefficients") = nb::none(),
        nb::arg("update") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("read_coefficients") = nb::none());
}

}  // namespace ttnn::operations::experimental::transformer
