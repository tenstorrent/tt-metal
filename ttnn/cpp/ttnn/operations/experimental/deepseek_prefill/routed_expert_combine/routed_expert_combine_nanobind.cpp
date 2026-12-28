// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_combine_nanobind.hpp"

#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "routed_expert_combine.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::detail {

void bind_routed_expert_combine(nb::module_& mod) {
    ttnn::bind_function<"routed_expert_combine", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            unified_routed_expert_moe, routed_expert_rms_norm and combine as one program. The experts
            run on the first 8 core rows and combine on the row below them. Combine takes each local
            expert's rows as soon as every expert core has written its share, and applies the expert's
            output RMSNorm while it untilizes them, so it overlaps the experts that are still running.

            Args:
                dispatched_buffer (ttnn.Tensor): dispatch's output tokens, (1, 1, rows, hidden_dim),
                    BFLOAT16 ROW_MAJOR.
                dispatched_metadata (ttnn.Tensor): dispatch's output metadata, as for combine.
                expert_region_offsets (ttnn.Tensor): UINT32 first row of each global expert.
                expert_token_counts (ttnn.Tensor): UINT32 row count of each global expert.
                global_expert_idx_table (ttnn.Tensor): UINT32 local expert -> global expert table.
                up_projs (List[ttnn.Tensor]): one up projection per local expert.
                down_projs (List[ttnn.Tensor]): one down projection per local expert.
                norm_scales (List[ttnn.Tensor]): one BFLOAT16 TILE norm scale per local expert.

            Keyword Args:
                epsilon (float): added to the norm's mean of squares.
                max_dispatched_tokens_per_expert (int): rows one expert can receive.
                dispatch_group_size (int): devices in the dispatch group.
                num_experts_per_tok (int): experts each token is routed to.
                seq_len_per_chip (int): tokens on each device.
                compute_kernel_config (ttnn.DeviceComputeKernelConfig): the experts' matmuls.
                activation (ttnn.RoutedExpertActivation): an ungated activation. Defaults to ReluSquared.
                cluster_axis (int): mesh axis combine communicates along. Defaults to 0.
                num_links (int): fabric links. Defaults to 1.
                topology (ttnn.Topology): Linear or Ring. Defaults to Linear.

            Returns:
                ttnn.Tensor: combine's output, (1, 1, seq_len_per_chip, num_experts_per_tok, hidden_dim),
                BFLOAT16 ROW_MAJOR. Slots of experts outside this dispatch group are uninitialized.
        )doc",
        &ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::routed_expert_combine,
        nb::arg("dispatched_buffer").noconvert(),
        nb::arg("dispatched_metadata").noconvert(),
        nb::arg("expert_region_offsets").noconvert(),
        nb::arg("expert_token_counts").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("up_projs"),
        nb::arg("down_projs"),
        nb::arg("norm_scales"),
        nb::kw_only(),
        nb::arg("epsilon"),
        nb::arg("max_dispatched_tokens_per_expert"),
        nb::arg("dispatch_group_size"),
        nb::arg("num_experts_per_tok"),
        nb::arg("seq_len_per_chip"),
        nb::arg("compute_kernel_config").noconvert(),
        nb::arg("activation") = nb::cast(unified_routed_expert_ffn::RoutedExpertActivation::ReluSquared),
        nb::arg("cluster_axis") = 0,
        nb::arg("num_links") = 1,
        nb::arg("topology") = nb::cast(tt::tt_fabric::Topology::Linear));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::detail
