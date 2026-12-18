// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::swa_halo_attention {

// Everything the public entry resolved before launch. The default program hash covers every field (and the specs
// of the tensor args), so each one is part of the compiled identity:
//   scale            compile-time kernel value (fp32 bits of scale and of 1 / scale, computed in double)
//   fabric_2d        "1D" not in str(ttnn.get_fabric_config()): picks the fabric route words
//   ablate           the SWA_ABLATE environment value read by the entry (perf ablation defines; "" in production)
struct SwaHaloAttentionParams {
    uint32_t num_q_heads = 16;
    uint32_t num_kv_heads = 2;
    uint32_t head_dim = 192;
    uint32_t v_head_dim = 128;
    double scale = 0.0;  // Python float, kept as a double
    uint32_t window = 128;
    uint32_t chunk = 5120;
    int64_t cluster_axis = 0;  // Python int: may be out of range, refused by validation
    int64_t num_links = 2;     // Python int: may be < 1, refused by validation
    // compute_kernel_config resolved: None -> default_compute_kernel_config() (HiFi4, fp32 DEST, exact math).
    // Passed as is to both compute kernels' config, as the Python passed it.
    tt::tt_metal::ComputeConfigDescriptor compute_kernel_config;
    bool fabric_2d = true;
    std::string ablate;
};

struct SwaHaloAttentionInputs {
    Tensor q;           // [1, num_q_heads, R, head_dim] bf16 TILE DRAM interleaved
    Tensor kv;          // [1, num_kv_heads, R, head_dim + v_head_dim] bf16 TILE DRAM interleaved
    Tensor key_ring;    // [slots, num_kv_heads, window, head_dim] bfloat8_b TILE DRAM (read and rewritten)
    Tensor value_ring;  // [slots, num_kv_heads, window, v_head_dim] bfloat8_b TILE DRAM (read and rewritten)
    Tensor sink;        // [1, num_q_heads, 1, 1] fp32 TILE DRAM interleaved
    Tensor slot;        // [1, 1, 1, 1] uint32 device scalar (address patched per call)
    Tensor start;       // [1, 1, 1, 1] uint32 device scalar
    Tensor end;         // [1, 1, 1, 1] uint32 device scalar
    // Preallocated output: must equal the op's output spec exactly; must not share memory with any input.
    std::optional<Tensor> output_tensor;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;
using tensor_return_value_t = Tensor;

// The one support refusal of ttnn/ttnn/operations/swa_halo_attention (SUPPORTED axes, kv / ring dtype match, the
// kernel geometry). EXCLUSIONS is empty, so there is no ExcludedCell. Contract errors the Python raised as
// ValueError are thrown as std::invalid_argument (nanobind -> ValueError).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ZeroScale : std::domain_error {
    using std::domain_error::domain_error;
};

}  // namespace ttnn::operations::swa_halo_attention
