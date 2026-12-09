// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_gather.hpp"

#include "device/aten_gather_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn {

Tensor aten_gather(
    const Tensor& x,
    int32_t dim,
    const Tensor& index,
    const std::string& mode,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    using namespace operations::aten_gather;
    // Contract (ValueError), then SUPPORTED (UnsupportedAxisValue), then the regime's resident budget (SupportRefusal),
    // all before anything is allocated.
    const AtenGatherParams params = check_support(x, dim, index, mode, memory_config);
    // The output always reaches the device operation as a tensor: the planner (and so the factory choice) reads its
    // page geometry.
    const std::optional<Tensor> output =
        output_tensor.has_value()
            ? output_tensor
            : std::optional<Tensor>(create_device_tensor(aten_gather_output_spec(params, x, index), x.device()));
    return ttnn::prim::aten_gather(x, index, output, params);
}

}  // namespace ttnn
