// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/experimental/llk2_switch.hpp>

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
    // LLK 2.0 switch, read at launch (Switch::at_launch), so it is in the program-cache key. With it on, the program
    // factories select the 2.0 compute kernels they support (data_movement/common/llk2_datamove_select.hpp).
    tt::tt_metal::experimental::llk2::Switch llk2{};
};

struct EmbeddingInputs {
    Tensor input_tensor_arg;
    Tensor weight_arg;
    std::optional<Tensor> optional_output_tensor;
};

}  // namespace ttnn::prim
