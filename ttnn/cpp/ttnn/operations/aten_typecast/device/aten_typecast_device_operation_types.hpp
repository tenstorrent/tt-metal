// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_typecast {

// What the public entry resolved from (src, dst, memory_config). All structural: the default key hashes them with
// the tensor specs (the specs fix the page count and the input's buffer type; the device fixes the grid and the
// DRAM-bank anchors the plan reads).
struct AtenTypecastParams {
    uint32_t recipe = 0;                                                     // ::aten_typecast::recipe_id
    tt::tt_metal::DataType output_dtype = tt::tt_metal::DataType::BFLOAT16;  // HOLDER[dst]
    tt::tt_metal::MemoryConfig output_memory_config;                         // memory_config or DRAM interleaved
};

struct AtenTypecastInputs {
    const Tensor& input;
    // Preallocated output; must match the spec the op would allocate. May share x's buffer (in place).
    const std::optional<Tensor>& output;
};

// The one support refusal reachable: layout != TILE (src / dst outside the nine dtypes and a wrong holder are
// ValueError, thrown as std::invalid_argument; EXCLUSIONS is empty).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_typecast
