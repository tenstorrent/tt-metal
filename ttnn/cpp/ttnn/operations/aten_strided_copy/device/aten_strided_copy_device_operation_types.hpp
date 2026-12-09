// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_strided_copy {

// What the caller chose, as resolved by the public entry. The program key (compute_program_hash) holds size, the
// output memory config and the solved plan's structure; stride and storage_offset reach it only through that
// structure, and override_runtime_arguments writes the runtime-arg values they set, with the tensor addresses.
struct AtenStridedCopyParams {
    std::vector<uint32_t> size;                       // output shape, rank 1..8, every entry >= 1
    std::vector<int64_t> stride;                      // element strides into flat(src), >= 0
    int64_t storage_offset = 0;                       // >= 0
    tt::tt_metal::MemoryConfig output_memory_config;  // interleaved; default DRAM
};

struct AtenStridedCopyInputs {
    const Tensor& src;
    // Preallocated output (port addition); must match the spec the op would allocate. In place is refused.
    const std::optional<Tensor>& output;
};

// The Python contract's one reachable support refusal (ttnn.operations._op_contract.UnsupportedAxisValue): dtype
// outside {bfloat16, float32, int32}, layout other than TILE, a tile shape other than 32x32. EXCLUSIONS is empty, so
// there is no ExcludedCell. Malformed views raise std::invalid_argument (Python ValueError).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_strided_copy
