// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_rms_norm_nanobind.hpp"

#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"

#include "ttnn/operations/experimental/deepseek_prefill/routed_expert_rms_norm/routed_expert_rms_norm.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm::detail {

void bind_routed_expert_rms_norm(nb::module_& mod) {
    ttnn::bind_function<"routed_expert_rms_norm", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Per-expert output RMSNorm for DeepSeek prefill MoE, in place on the experts' shared
            output buffer:

                y[r] = y[r] / sqrt(mean(y[r] ** 2) + epsilon) * gammas[e]

            for the rows of each local expert e's region. Each device looks up
            g = global_expert_idx_table[e] and reads expert_region_offsets[g] and
            expert_token_counts[g] from its own DRAM, so only the ceil_tile(count) rows starting
            at the region offset are normalized, with no host round-trip. Every other row of y is
            left untouched.

            Args:
                y (ttnn.Tensor): 2D BFLOAT8_B TILE-layout DRAM interleaved tensor, written in place.
                expert_region_offsets (ttnn.Tensor): UINT32 DRAM interleaved tensor of per global
                    expert first rows, each a multiple of TILE_HEIGHT (32).
                expert_token_counts (ttnn.Tensor): UINT32 DRAM interleaved tensor of per global
                    expert row counts.
                global_expert_idx_table (ttnn.Tensor): UINT32 DRAM interleaved tensor mapping
                    local_expert_id -> global_expert_id.
                gammas (List[ttnn.Tensor]): one BFLOAT16 TILE-layout DRAM interleaved weight of
                    hidden_dim elements per local expert, in local expert order.

            Keyword Args:
                epsilon (float): added to the mean of squares.
                compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): defaults to
                    HiFi4 with fp32 accumulation.

            Returns:
                ttnn.Tensor: y.
        )doc",
        &ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm::routed_expert_rms_norm,
        nb::arg("y").noconvert(),
        nb::arg("expert_region_offsets").noconvert(),
        nb::arg("expert_token_counts").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("gammas"),
        nb::kw_only(),
        nb::arg("epsilon"),
        nb::arg("compute_kernel_config").noconvert() = nb::none());
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm::detail
