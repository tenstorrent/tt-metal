// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include <tt_stl/cleanup.hpp>
#include "ttnn/tensor/to_string.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_impl.hpp"

#include "ttnn/graph/graph_serialization.hpp"

namespace ttnn {

std::string to_string(const Tensor& tensor) {
    tt::tt_metal::GraphTracker::instance().track_function_start("ttnn::to_string", tensor);
    auto end_tracking = ttsl::make_cleanup([]() { tt::tt_metal::GraphTracker::instance().track_function_end(); });
    return ttnn::tensor_impl::to_string(tensor);
}

}  // namespace ttnn
