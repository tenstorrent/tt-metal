// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_typecast.hpp"

#include "device/aten_typecast_device_operation.hpp"
#include "device/aten_typecast_program_factory.hpp"

namespace ttnn {

Tensor aten_typecast(
    const Tensor& x,
    const std::string& src,
    const std::string& dst,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    namespace op = operations::aten_typecast;
    // The framework allocates the output before it validates: refuse here first, in the Python's order.
    op::check_support(x, src, dst);
    const op::AtenTypecastParams params{
        .recipe = op::select_recipe(src, dst),
        .output_dtype = op::holder_of(dst),
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    return ttnn::prim::aten_typecast(x, output_tensor, params);
}

}  // namespace ttnn
