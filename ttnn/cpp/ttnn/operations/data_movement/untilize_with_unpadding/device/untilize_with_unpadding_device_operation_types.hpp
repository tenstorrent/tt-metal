// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct UntilizeWithUnpaddingParams {
    ttnn::Shape output_tensor_end{};
    tt::tt_metal::MemoryConfig output_mem_config;
    bool use_multicore = false;
    bool fp32_dest_acc_en = false;
    bool enough_space_height = false;
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids = std::nullopt;
    // Opts into one program for every shape; see
    // untilize_with_unpadding_interleaved_is_shape_free. ttnn::prim::untilize_with_unpadding
    // clears the flag where it has no effect, so a set flag means the call runs shape-free.
    bool runtime_rows = false;
};

}  // namespace ttnn::prim
