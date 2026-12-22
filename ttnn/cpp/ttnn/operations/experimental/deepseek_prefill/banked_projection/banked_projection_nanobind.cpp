// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "banked_projection_nanobind.hpp"
#include "banked_projection.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::banked_projection::detail {
void bind_experimental_banked_projection_operation(nb::module_& mod) {
    ttnn::bind_function<"banked_projection", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Blackhole projection using HiFi2, FP32 partials and tiled BF16 or BFP8_B inputs.
            WQ-B maps [1,1,160,1280] to [1,1,160,32768] in interleaved DRAM.
            Engram maps [1,1,160,6144] to [1,1,160,25600] in interleaved DRAM.
            WO-A maps [1,8,160,4096] to [1,1,160,8192] in interleaved L1.
            Output dtype defaults to BF16. WO-A also supports BFP8_B directly for WO-B.
            The tiled BFP8_B weight is width-sharded over eight DRAM banks, one
            32-wide shard per bank. Each shard stores K-major runs of tiles in
            worker order. Split the bank's columns evenly (wider first) across
            11 workers for WQ-B and Engram or 10 for WO-A.
        )doc",
        &banked_projection,
        nb::arg("x").noconvert(),
        nb::arg("weight").noconvert(),
        nb::kw_only(),
        nb::arg("dtype") = tt::tt_metal::DataType::BFLOAT16);
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::banked_projection::detail
