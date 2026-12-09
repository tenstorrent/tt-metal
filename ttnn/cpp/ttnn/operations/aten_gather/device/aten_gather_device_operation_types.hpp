// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_gather {

// The Python entry's `mode` argument ("gather" | "index_select" | "embedding").
enum class GatherMode : uint8_t { Gather, IndexSelect, Embedding };

// Everything the public entry resolved before launch. Every field is structural, so the device operation keeps the
// default program hash (attributes + tensor specs); the tensor addresses are the only per-call values and the
// factories' override_runtime_arguments rewrite them.
struct AtenGatherParams {
    GatherMode mode = GatherMode::Gather;
    // The indexed dim of x, normalized to [0, rank) by the entry (a negative dim counts from the end).
    uint32_t dim = 0;
    // The output's placement: the caller's memory_config, or DRAM_MEMORY_CONFIG when none was given.
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenGatherInputs {
    const Tensor& x;
    const Tensor& index;
    // Preallocated output (port-only); its spec must equal the one the op allocates. In place is refused.
    const std::optional<Tensor>& output;
};

// Refusals of the support contract, named after ttnn.operations._op_contract. The Python raised
// UnsupportedAxisValue from SUPPORTED (reachable through the "layout" axis) and the base SupportRefusal from
// select_variant (a gather stage over the resident budget). EXCLUSIONS is empty: no ExcludedCell.
// Contract violations (Python ValueError) are std::invalid_argument.
struct SupportRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct UnsupportedAxisValue : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};

}  // namespace ttnn::operations::aten_gather
