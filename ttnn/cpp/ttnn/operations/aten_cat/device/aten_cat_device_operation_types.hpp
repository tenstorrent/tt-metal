// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_cat {

// What the public entry resolved: the canonical cat dim (0 <= dim < rank of the kept inputs) and the output's
// memory config (the caller's, else DRAM interleaved). Both structural: the default program key hashes them plus
// the specs of every kept input and the optional output.
struct AtenCatParams {
    uint32_t dim = 0;
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenCatInputs {
    // The inputs with elements, in call order, repeats kept (the empty ones are dropped by the entry).
    std::vector<Tensor> inputs;
    // Preallocated output (keyword-only output_tensor); must match the spec the op would allocate.
    std::optional<Tensor> output;
};

// The one refusal of the support contract (SUPPORTED, plus the shared-buffer-type cap). EXCLUSIONS is empty, so
// there is no ExcludedCell. Contract violations the Python raised as ValueError throw std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_cat
