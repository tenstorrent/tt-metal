// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_sort.hpp"

#include <stdexcept>

#include <fmt/format.h>

#include "device/aten_sort_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_sort::AtenSortParams;
using operations::aten_sort::UnsupportedAxisValue;

constexpr uint32_t kMaxRank = 8;

void refuse(const std::string& message) { throw std::invalid_argument(message); }

}  // namespace

std::tuple<Tensor, Tensor> aten_sort(
    const Tensor& x,
    const std::string& mode,
    int32_t dim,
    std::optional<int64_t> k,
    bool descending,
    bool largest,
    bool sorted,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    // The Python validate(), in its order (ValueError -> std::invalid_argument).
    const bool is_topk = mode == "topk";
    if (mode != "sort" && !is_topk) {
        refuse(fmt::format("aten_sort: mode must be 'sort' or 'topk', got '{}'", mode));
    }
    const DataType dtype = x.dtype();
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && dtype != DataType::INT32) {
        refuse(fmt::format("aten_sort: x dtype must be bfloat16, float32 or int32, got {}", dtype));
    }
    const auto& shape = x.logical_shape();
    const auto rank = static_cast<int32_t>(shape.rank());
    if (rank == 0 || rank > static_cast<int32_t>(kMaxRank)) {
        refuse(fmt::format("aten_sort: x rank must be 1..{}, got {}", kMaxRank, rank));
    }
    for (int32_t i = 0; i < rank; ++i) {
        if (shape[i] == 0) {
            refuse(fmt::format("aten_sort: x has a dim of size 0: {}", shape));
        }
    }
    if (dim < -rank || dim >= rank) {
        refuse(fmt::format("aten_sort: dim must be an int in [{}, {}), got {}", -rank, rank, dim));
    }
    if (!is_topk) {
        if (k.has_value()) {
            refuse("aten_sort: k is a topk argument; it must be None for mode='sort'");
        }
        if (!largest) {
            refuse("aten_sort: largest=False is a topk argument; not valid for mode='sort'");
        }
        if (!sorted) {
            refuse("aten_sort: sorted=False is a topk argument; not valid for mode='sort'");
        }
    } else if (descending) {
        refuse("aten_sort: descending=True is a sort argument; use largest for mode='topk'");
    }
    const auto d = static_cast<uint32_t>(((dim % rank) + rank) % rank);
    if (is_topk) {
        if (!k.has_value()) {
            refuse("aten_sort: topk needs an int k, got None");
        }
        if (*k < 1 || *k > static_cast<int64_t>(shape[d])) {
            refuse(fmt::format("aten_sort: selected index k out of range: k={}, x.shape[{}]={}", *k, d, shape[d]));
        }
    }
    if (x.memory_config().is_sharded()) {
        refuse("aten_sort: sharded x is not accepted (interleaved only)");
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        refuse("aten_sort: sharded output memory_config is not accepted (interleaved only)");
    }
    // Support gate: every other SUPPORTED axis value is admitted above; only the layout can be refused.
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_sort: layout={} not in SUPPORTED [TILE]", x.layout()));
    }

    // sorted=False runs the sorted program (a sorted result is a valid unsorted topk).
    const AtenSortParams params{
        .dim = d,
        .descending = is_topk ? largest : descending,
        .is_topk = is_topk,
        .k = is_topk ? static_cast<uint32_t>(*k) : 0u,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    std::optional<Tensor> values_output;
    std::optional<Tensor> indices_output;
    if (output_tensors.has_value()) {
        TT_FATAL(
            output_tensors->size() == 2,
            "aten_sort: output_tensors takes one entry per output (values, indices), got {}",
            output_tensors->size());
        values_output = (*output_tensors)[0];
        indices_output = (*output_tensors)[1];
    }
    auto outputs = ttnn::prim::aten_sort(x, values_output, indices_output, params);
    return {std::move(outputs[0]), std::move(outputs[1])};
}

}  // namespace ttnn
