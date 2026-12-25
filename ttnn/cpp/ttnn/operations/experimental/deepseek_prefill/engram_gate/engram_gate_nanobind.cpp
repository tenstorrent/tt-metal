// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "engram_gate_nanobind.hpp"
#include "engram_gate.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::engram_gate::detail {
void bind_experimental_engram_gate_operation(nb::module_& mod) {
    ttnn::bind_function<"engram_gate", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Compute four DeepSeek Flash Engram gates per token on Blackhole.
            All tensors are interleaved DRAM with ordinary 32x32 tiles.
            streams is BF16 or FP32 [1,1,160,20480] and projected is BF16 [1,1,160,25600].
            Each has four consecutive 5120-channel streams or keys. The trailing
            value in projected is ignored. weight is FP32 [1,1,32,20480], the
            product of the query and key weights repeated on all 32 rows.
            eps is a positive finite RMS normalization epsilon.
            Returns FP32 [1,1,160,4] in stream order.
        )doc",
        &engram_gate,
        nb::arg("streams").noconvert(),
        nb::arg("projected").noconvert(),
        nb::arg("weight").noconvert(),
        nb::arg("eps"));
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::engram_gate::detail
