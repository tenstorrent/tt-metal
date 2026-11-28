// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <stdexcept>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

// Everything the public entry resolved. All structural: the default program key hashes them with the
// tensor specs (no compute_program_hash).
struct A2aWkvB2Params {
    // Signed like the Python ints: a negative value is refused by the contract check (ValueError /
    // NotImplementedError), not by the binding's conversion (TypeError).
    int32_t cluster_axis = 1;
    int32_t num_links = 2;
    // The caller's config, or default_compute_kernel_config() (HiFi2, no fp32 DEST acc, exact math).
    tt::tt_metal::ComputeConfigDescriptor compute_config;
};

struct A2aWkvB2Inputs {
    const Tensor& input_tensor;  // attn [1, H, T, L] per chip, bf16 row-major, DRAM interleaved
    const Tensor& weight;        // W [1, H, L, V] per chip, bf8_b tiled, DRAM interleaved
};

// Python raises UnsupportedAxisValue (SUPPORTED); EXCLUSIONS is empty, so no ExcludedCell.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Python raises NotImplementedError when num_links != streams per direction; the binding raises it as such.
struct NumLinksNotImplemented : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Shape-contract violations (Python ValueError) are thrown as std::invalid_argument.

}  // namespace ttnn::operations::a2a_wkv_b2
