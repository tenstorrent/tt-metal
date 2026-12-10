// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_sort {

// What the public entry resolved: every field is structural (it changes the compiled program), so every field is in
// the program hash (AtenSortDeviceOperation::compute_program_hash, with x's spec; the preallocated outputs are left
// out). `sorted` is not an attribute: sorted=False runs the sorted program.
struct AtenSortParams {
    uint32_t dim = 0;                                 // dim % rank
    bool descending = false;                          // order_of(mode, descending, largest) == "descending"
    bool is_topk = false;                             // mode == "topk"
    uint32_t k = 0;                                   // topk's k; 0 for a sort
    tt::tt_metal::MemoryConfig output_memory_config;  // memory_config or DRAM_MEMORY_CONFIG
};

// Outputs in return order: values (x's dtype), indices (int32). Preallocated outputs are optional each.
struct AtenSortInputs {
    const Tensor& input;
    const std::optional<Tensor>& values_output;
    const std::optional<Tensor>& indices_output;
};

using AtenSortSpecs = std::vector<tt::tt_metal::TensorSpec>;  // {values, indices}
using AtenSortOutputs = std::vector<Tensor>;                  // {values, indices}

// The one support refusal the Python can reach: layout != TILE (every other SUPPORTED axis value is admitted or
// refused earlier with ValueError, which the port throws as std::invalid_argument). EXCLUSIONS is empty: no
// ExcludedCell.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_sort
