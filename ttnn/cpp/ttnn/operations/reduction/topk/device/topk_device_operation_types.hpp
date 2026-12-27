// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

#include <cstdint>
#include <optional>
#include <tuple>

namespace ttnn::prim {
struct TopkParams {
    uint32_t k{};
    // Logical width of the outputs; k is the tile-aligned width the kernels write.
    std::optional<uint32_t> output_k;
    int8_t dim{};
    bool largest{};
    bool sorted{};
    // When true, the bitonic sort/merge/rebuild stages keep the lowest index among equal values, so
    // ties are broken deterministically instead of by array position. Off by default: it changes
    // which index is returned for tied values, so callers must opt in.
    bool stable{};
    tt::tt_metal::MemoryConfig output_memory_config;
    tt::tt_metal::CoreRangeSet sub_core_grids;
    // L1 address of a Tensor prefetcher op signal (GetTensorPrefetcherSignalAddress) that the one core writing
    // the outputs raises once they have landed. Part of the program hash: the writer takes it as a define.
    std::optional<uint32_t> prefetcher_signal_addr;
};

struct TopkInputs {
    Tensor input;
    std::optional<Tensor> indices;
    std::optional<std::tuple<Tensor, Tensor>> preallocated_outputs;
};
}  // namespace ttnn::prim
