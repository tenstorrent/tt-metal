// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_layer_norm {

// What the public entry resolved. The compute kernel config is not an attribute: the Python op always used
// gen_layer_norm's default (HiFi4, exact math, fp32 DEST, no packer L1 acc, half sync), a constant of the factory.
struct AtenLayerNormParams {
    // Per-call scalar: a compute common runtime arg (fp32 bits of float(eps)). Left out of the program hash;
    // override_runtime_arguments re-applies it.
    double eps = 1e-5;
    // k = len(normalized_shape), already validated against x's shape.
    uint32_t normalized_dims = 1;
    // native_layer_norm (mean / rstd outputs) vs layer_norm.
    bool stats = true;
    // out's, mean's and rstd's placement: memory_config, or DRAM interleaved.
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenLayerNormInputs {
    const Tensor& input;
    const std::optional<Tensor>& weight;
    const std::optional<Tensor>& bias;
    // Preallocated outputs in return order (out, mean, rstd); each may be std::nullopt. Size 3, or empty.
    const std::vector<std::optional<Tensor>>& output_tensors;
};

// Output indices of spec_return_value_t / tensor_return_value_t (std::vector<std::optional<...>> of size 3;
// mean / rstd are std::nullopt when stats=false).
namespace output_index {
enum : uint32_t { OUT, MEAN, RSTD, COUNT };
}  // namespace output_index

// The only support refusal aten_layer_norm raises (SUPPORTED dtype / layout, and exact_path_or_refuse);
// EXCLUSIONS is empty, so no ExcludedCell. Raised in Python as ttnn.operations._op_contract.UnsupportedAxisValue.
// Malformed calls (the Python ValueError) throw std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_layer_norm
