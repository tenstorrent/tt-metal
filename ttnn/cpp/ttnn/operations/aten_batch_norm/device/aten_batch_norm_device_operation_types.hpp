// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_batch_norm {

// What the public entry resolved. eps and momentum are per-call scalars: the program reads them as common runtime
// args (eps_bits, momentum_bits), so compute_program_hash leaves them out and override_runtime_arguments re-applies
// them on every hit. training and output_memory_config are structural (they pick the regime / the output placement).
struct AtenBatchNormParams {
    bool training = false;
    double momentum = 0.1;  // Python float: packed to fp32 bits where the Python packs it
    double eps = 1e-5;
    // memory_config, or DRAM_MEMORY_CONFIG when None (all three outputs use it).
    tt::tt_metal::MemoryConfig output_memory_config;
};

// Return order of the op (out, save_mean, save_invstd): index into output_tensors and the returned vector.
namespace output_index {
enum : uint32_t { OUT, SAVE_MEAN, SAVE_INVSTD, COUNT };
}  // namespace output_index

struct AtenBatchNormInputs {
    const Tensor& x;
    const std::optional<Tensor>& weight;
    const std::optional<Tensor>& bias;
    const std::optional<Tensor>& running_mean;  // train: updated in place by the writer
    const std::optional<Tensor>& running_var;   // train: updated in place by the writer
    // Preallocated outputs, output_index::COUNT entries (each may be std::nullopt). A given one must match the spec
    // the op would allocate exactly; none may share a buffer with an input (in place is refused).
    const std::vector<std::optional<Tensor>>& output_tensors;
};

// The one refusal of the Python contract a call can reach: SUPPORTED["layout"] (x not TILE). Every other SUPPORTED
// axis is pre-empted by a ValueError (std::invalid_argument) in _check_contract; EXCLUSIONS is empty.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_batch_norm
