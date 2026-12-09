// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_cumsum {

enum class ScanOp : uint8_t { Sum, Prod };

// torch's result dtype by name (aten_cumsum.result_dtype); its holder is float32 / bfloat16 / int32, and int16 /
// int8 / uint8 pick the compute kernel's narrow wrap.
enum class ResultDtype : uint8_t { Float32, Bfloat16, Int64, Int32, Int16, Int8, Uint8 };

// Where the scan runs in x's tiles (tag_dim_kind).
enum class DimKind : uint8_t { Last, SecondLast, Outer };

// Everything the entry resolved. All structural: the default program hash covers it with the tensor specs.
struct AtenCumsumParams {
    ScanOp op = ScanOp::Sum;
    ResultDtype result = ResultDtype::Float32;
    uint32_t dim = 0;  // canonical, 0 <= dim < rank
    DimKind dim_kind = DimKind::Last;
    tt::tt_metal::DataType output_dtype = tt::tt_metal::DataType::FLOAT32;  // HOLDER_OF_RESULT[result]
    tt::tt_metal::MemoryConfig output_memory_config;                        // default DRAM interleaved
};

struct AtenCumsumInputs {
    const Tensor& x;
    // Preallocated output; must match the spec the op would allocate and must not share x's buffer (no in place).
    const std::optional<Tensor>& output;
};

// The Python contract raises UnsupportedAxisValue only for x's layout (every other axis is always in SUPPORTED;
// EXCLUSIONS is empty, so there is no ExcludedCell). Contract violations are std::invalid_argument (ValueError).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_cumsum
