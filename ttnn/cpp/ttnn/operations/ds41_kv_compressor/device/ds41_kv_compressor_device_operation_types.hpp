// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <tuple>

#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::ds41_kv_compressor {

// What the public entry resolved. ratio / rows / math_fidelity shape the program and are in the key;
// valid and eps_bits are per-call runtime args, left out of the key by compute_program_hash and rewritten by
// the factory's override_runtime_arguments on every hit.
struct Ds41KvCompressorParams {
    uint32_t ratio = 2;     // 2 (p width 1024) or 1 (p width 512)
    uint32_t rows = 0;      // p's row count
    uint32_t valid = 0;     // complete groups, 0 <= valid <= rows / ratio (runtime arg)
    uint32_t eps_bits = 0;  // fp32 bit pattern of eps (runtime arg)
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
};

struct Ds41KvCompressorInputs {
    const Tensor& p;
    const Tensor& norm_weight;
    const Tensor& cos;
    const Tensor& sin;
    // Preallocated outputs (latent, records); each must match the spec the op would allocate.
    const std::optional<Tensor>& latent_output;
    const std::optional<Tensor>& records_output;
};

// (latent, records)
using Ds41KvCompressorSpecs = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
using Ds41KvCompressorOutputs = std::tuple<Tensor, Tensor>;

// The only support refusal the Python raises (EXCLUSIONS is empty): raised in Python as
// ttnn.operations._op_contract.UnsupportedAxisValue. Contract violations the Python raises as ValueError are
// thrown as std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::ds41_kv_compressor
