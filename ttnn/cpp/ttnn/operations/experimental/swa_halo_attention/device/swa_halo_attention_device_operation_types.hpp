// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include <tt-metalium/program_descriptors.hpp>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ExcludedCell : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct SwaHaloAttentionParams {
    uint32_t num_q_heads = 16;
    uint32_t num_kv_heads = 2;
    uint32_t head_dim = 192;
    uint32_t v_head_dim = 128;
    float scale = 0.07216878364870322f;  // 192**-0.5
    uint32_t window = 128;
    uint32_t chunk = 5120;
    uint32_t cluster_axis = 0;
    uint32_t num_links = 2;
    tt::tt_metal::ComputeConfigDescriptor compute_kernel_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .math_approx_mode = false,
    };
};

struct SwaHaloAttentionInputs {
    Tensor q;
    Tensor kv;
    Tensor key_ring;
    Tensor value_ring;
    Tensor sink;
    Tensor slot;
    Tensor start;
    Tensor end;
    std::optional<Tensor> output_tensor;
};

}  // namespace ttnn::experimental::prim
