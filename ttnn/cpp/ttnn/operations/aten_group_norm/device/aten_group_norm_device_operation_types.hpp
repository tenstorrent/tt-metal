// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_group_norm {

// aten_group_norm.py MEMORY_FORMATS: "contiguous" (torch's NCHW tensor, rank >= 2) or "channels_last" ((N, 1, HxW, C)).
enum class MemoryFormat : uint8_t { CONTIGUOUS, CHANNELS_LAST };

// The program a call runs (aten_group_norm() of the Python entry), a function of the attributes and x's rank / tile
// padding, so it is derived (detail::select_path), never an attribute:
//   LANES   contiguous rank 2 / 3, and channels_last with tile padding (aten_group_norm_lanes.py)
//   ENGINE  channels_last, tile-aligned (aten_group_norm_engine.py + aten_group_norm_program_descriptor.py)
//   NCHW    contiguous rank >= 4 (aten_group_norm_nchw.py)
enum class ProgramPath : uint8_t { LANES, ENGINE, NCHW };

// What the public entry resolved. Every field is structural (eps reaches the kernels as a named compile-time arg,
// the fp32 bits of float(eps), in all three programs), so the key keeps them all. The compute kernel config is not
// an attribute: compute_kernel_config() of the Python is fixed (HiFi4, exact, fp32 DEST, no packer L1 acc, half sync).
struct AtenGroupNormParams {
    uint32_t num_samples = 0;  // N
    uint32_t channels = 0;     // C
    uint32_t hxw = 0;          // HxW
    uint32_t num_groups = 0;   // group
    double eps = 1e-5;         // Python float; packed to fp32 bits where the kernels take it
    bool return_stats = true;  // native_group_norm (mean / rstd written) vs group_norm
    MemoryFormat memory_format = MemoryFormat::CONTIGUOUS;
    // out's, mean's and rstd's placement: memory_config, or DRAM interleaved.
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenGroupNormInputs {
    const Tensor& input;
    const std::optional<Tensor>& weight;
    const std::optional<Tensor>& bias;
    // Preallocated outputs in return order (out, mean, rstd), each possibly std::nullopt. Size 3, or empty.
    const std::vector<std::optional<Tensor>>& output_tensors;
};

// Indices of spec_return_value_t / tensor_return_value_t (std::vector<std::optional<...>> of size 3; mean / rstd
// std::nullopt when return_stats is false).
namespace output_index {
enum : uint32_t { OUT, MEAN, RSTD, COUNT };
}  // namespace output_index

// The only support refusal the Python raises: a SUPPORTED axis outside its list, and the weight / bias dtype that
// differs from x's. EXCLUSIONS is empty, so no ExcludedCell. Raised in Python as
// ttnn.operations._op_contract.UnsupportedAxisValue. Contract errors (the Python ValueError) throw
// std::invalid_argument; an L1 plan that fits nowhere (the Python ValueError of _plan) too.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_group_norm
