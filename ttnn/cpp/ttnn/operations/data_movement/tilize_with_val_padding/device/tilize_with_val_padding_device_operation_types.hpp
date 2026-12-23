// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct TilizeWithValPaddingParams {
    ttnn::Shape output_padded_shape{};
    ttnn::PadValue pad_value;
    tt::tt_metal::MemoryConfig output_mem_config;
    tt::tt_metal::DataType output_dtype{tt::tt_metal::DataType::INVALID};
    bool use_multicore{};
    bool enough_space_height{};
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
    // Opts into one program for every shape; see
    // tilize_with_val_padding_interleaved_is_shape_free. ttnn::prim::tilize_with_val_padding
    // clears the flag where it has no effect, so a set flag means the call runs shape-free.
    bool runtime_rows = false;
};

}  // namespace ttnn::prim
