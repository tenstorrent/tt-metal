// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

enum class EmbeddingsType { GENERIC, PADDED, BINARY };
enum class EmbeddingsIndexType { UINT32, BFP16 };

struct EmbeddingParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    bool tilized = false;
    EmbeddingsType embeddings_type = EmbeddingsType::GENERIC;
    std::optional<uint32_t> pad_token;
    // Fused tilized gather with an interleaved output: derive the per-core rows on device so one
    // program serves every index length and table row count. Default: main's host split.
    bool runtime_rows = false;
    // The cores to run on. Unset: the whole compute grid.
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
};

struct EmbeddingInputs {
    Tensor input_tensor_arg;
    Tensor weight_arg;
    std::optional<Tensor> optional_output_tensor;
};

}  // namespace ttnn::prim
