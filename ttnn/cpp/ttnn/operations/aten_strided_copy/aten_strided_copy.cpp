// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_strided_copy.hpp"

#include <limits>
#include <stdexcept>

#include <fmt/format.h>
#include <tt_stl/fmt.hpp>

#include "device/aten_strided_copy_device_operation.hpp"

namespace ttnn {

Tensor aten_strided_copy(
    const Tensor& src,
    const std::vector<int64_t>& size,
    const std::vector<int64_t>& stride,
    int64_t storage_offset,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // size is narrowed to uint32 below: refuse what the narrowing would change, as the Python's size checks do
    for (const int64_t z : size) {
        if (z < 1) {
            throw std::invalid_argument(fmt::format("aten_strided_copy: every size must be >= 1, got {}", size));
        }
        if (z > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument(
                fmt::format("aten_strided_copy: the view addresses an element outside the storage (size {})", size));
        }
    }
    operations::aten_strided_copy::AtenStridedCopyParams params{
        .size = std::vector<uint32_t>(size.begin(), size.end()),
        .stride = stride,
        .storage_offset = storage_offset,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    // refused before anything is allocated (the framework allocates the output before validating)
    operations::aten_strided_copy::check_support(params, {.src = src, .output = output_tensor});
    return ttnn::prim::aten_strided_copy(src, output_tensor, params);
}

}  // namespace ttnn
