// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cumsum.hpp"

#include <array>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "device/aten_cumsum_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_cumsum::AtenCumsumParams;
using operations::aten_cumsum::DimKind;
using operations::aten_cumsum::ResultDtype;
using operations::aten_cumsum::ScanOp;
using tt::tt_metal::DataType;

// HOLDER: x's holder per src.
constexpr std::array<std::pair<std::string_view, DataType>, 8> kHolder{{
    {"float32", DataType::FLOAT32},
    {"bfloat16", DataType::BFLOAT16},
    {"bool", DataType::BFLOAT16},
    {"int64", DataType::INT32},
    {"int32", DataType::INT32},
    {"int16", DataType::INT32},
    {"int8", DataType::INT32},
    {"uint8", DataType::INT32},
}};

// OUT_CLASS keys, with the result enum and HOLDER_OF_RESULT.
struct ResultEntry {
    std::string_view name;
    ResultDtype result;
    DataType holder;
};
constexpr std::array<ResultEntry, 7> kResults{{
    {"float32", ResultDtype::Float32, DataType::FLOAT32},
    {"bfloat16", ResultDtype::Bfloat16, DataType::BFLOAT16},
    {"int64", ResultDtype::Int64, DataType::INT32},
    {"int32", ResultDtype::Int32, DataType::INT32},
    {"int16", ResultDtype::Int16, DataType::INT32},
    {"int8", ResultDtype::Int8, DataType::INT32},
    {"uint8", ResultDtype::Uint8, DataType::INT32},
}};

const ResultEntry* find_result(std::string_view name) {
    for (const auto& entry : kResults) {
        if (entry.name == name) {
            return &entry;
        }
    }
    return nullptr;
}

}  // namespace

Tensor aten_cumsum(
    const Tensor& x,
    int64_t dim,
    const std::string& op,
    const std::optional<std::string>& src,
    const std::optional<std::string>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // _check_contract, in the Python's order.
    if (op != "sum" && op != "prod") {
        throw std::invalid_argument(fmt::format("aten_cumsum: op must be one of ('sum', 'prod'), got '{}'", op));
    }
    std::string_view src_name;
    if (src.has_value()) {
        const auto* holder =
            std::find_if(kHolder.begin(), kHolder.end(), [&](const auto& entry) { return entry.first == *src; });
        if (holder == kHolder.end()) {
            throw std::invalid_argument(fmt::format(
                "aten_cumsum: src must be one of ('float32', 'bfloat16', 'bool', 'int64', 'int32', 'int16', 'int8', "
                "'uint8'), got '{}'",
                *src));
        }
        if (x.dtype() != holder->second) {
            throw std::invalid_argument(fmt::format(
                "aten_cumsum: x of dtype {} is not the holder of src '{}' ({})", x.dtype(), *src, holder->second));
        }
        src_name = holder->first;
    } else {
        switch (x.dtype()) {
            case DataType::FLOAT32: src_name = "float32"; break;
            case DataType::BFLOAT16: src_name = "bfloat16"; break;
            case DataType::INT32: src_name = "int32"; break;
            default:
                throw std::invalid_argument(
                    fmt::format("aten_cumsum: x dtype {} is not a holder (float32, bfloat16, int32)", x.dtype()));
        }
    }
    if (dtype.has_value() && find_result(*dtype) == nullptr) {
        throw std::invalid_argument(fmt::format(
            "aten_cumsum: dtype must be one of ('float32', 'bfloat16', 'int64', 'int32', 'int16', 'int8', 'uint8'), "
            "got '{}'",
            *dtype));
    }
    const auto& shape = x.logical_shape();
    const auto rank = static_cast<int64_t>(shape.rank());
    if (rank == 0) {
        throw std::invalid_argument("aten_cumsum: x must have rank >= 1");
    }
    for (int64_t i = 0; i < rank; ++i) {
        if (shape[static_cast<int32_t>(i)] == 0) {
            throw std::invalid_argument(fmt::format("aten_cumsum: x has a dim of size 0 (shape {})", shape));
        }
    }
    if (dim < -rank || dim >= rank) {
        throw std::invalid_argument(fmt::format("aten_cumsum: dim {} out of range for a rank-{} x", dim, rank));
    }
    if (x.memory_config().is_sharded()) {
        throw std::invalid_argument("aten_cumsum: sharded x is not supported (interleaved DRAM or L1 only)");
    }
    if (memory_config.has_value() && memory_config->is_sharded()) {
        throw std::invalid_argument("aten_cumsum: memory_config must be interleaved (DRAM or L1), not sharded");
    }

    // result_dtype: dtype= when given, else src for a float src, else int64.
    std::string_view result_name = "int64";
    if (dtype.has_value()) {
        result_name = *dtype;
    } else if (src_name == "float32" || src_name == "bfloat16") {
        result_name = src_name;
    }
    const ResultEntry& result = *find_result(result_name);

    const auto canonical = static_cast<uint32_t>(((dim % rank) + rank) % rank);
    DimKind dim_kind = DimKind::Outer;
    if (canonical == rank - 1) {
        dim_kind = DimKind::Last;
    } else if (canonical == rank - 2) {
        dim_kind = DimKind::SecondLast;
    }

    const AtenCumsumParams params{
        .op = op == "prod" ? ScanOp::Prod : ScanOp::Sum,
        .result = result.result,
        .dim = canonical,
        .dim_kind = dim_kind,
        .output_dtype = result.holder,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    // The framework allocates the output before it validates: refuse here, before anything is allocated.
    operations::aten_cumsum::check_support(params, {.x = x, .output = output_tensor});
    return ttnn::prim::aten_cumsum(x, output_tensor, params);
}

}  // namespace ttnn
