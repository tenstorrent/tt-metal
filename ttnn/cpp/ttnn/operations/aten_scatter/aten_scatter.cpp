// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_scatter.hpp"

#include <cmath>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include <tt_stl/assert.hpp>

#include "device/aten_scatter_device_operation.hpp"
#include "device/aten_scatter_planner.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

namespace {

using operations::aten_scatter::AtenScatterMode;
using operations::aten_scatter::AtenScatterParams;
using operations::aten_scatter::AtenScatterReduce;
using operations::aten_scatter::AtenScatterSource;
using operations::aten_scatter::UnsupportedAxisValue;

constexpr uint32_t kMaxRank = 8;
constexpr double kBf16Max = 3.3895313892515355e38;
constexpr double kF32Max = 3.4028234663852886e38;
constexpr double kInt32Lo = -2147483648.0;
constexpr double kInt32End = 2147483648.0;

[[noreturn]] void entry_fail(const std::string& what) { throw std::invalid_argument("aten_scatter: " + what); }

bool entry_on_device(const Tensor& t) { return is_device_tensor(t); }

AtenScatterReduce parse_reduce(const std::optional<std::string>& reduce) {
    if (!reduce.has_value()) {
        return AtenScatterReduce::NONE;
    }
    const std::string& r = *reduce;
    if (r == "sum") {
        return AtenScatterReduce::SUM;
    }
    if (r == "prod") {
        return AtenScatterReduce::PROD;
    }
    if (r == "mean") {
        return AtenScatterReduce::MEAN;
    }
    if (r == "amax") {
        return AtenScatterReduce::AMAX;
    }
    if (r == "amin") {
        return AtenScatterReduce::AMIN;
    }
    entry_fail(fmt::format("reduce must be one of (None, 'sum', 'prod', 'mean', 'amax', 'amin'), got '{}'", r));
}

// Contract check 7: a number x's dtype cannot hold (torch raises).
void check_number(DataType x_dtype, const AtenScatterSource& src) {
    if (std::holds_alternative<bool>(src)) {
        return;
    }
    if (x_dtype == DataType::INT32) {
        if (const auto* d = std::get_if<double>(&src)) {
            if (std::isnan(*d) || std::isinf(*d)) {
                entry_fail(fmt::format("{} cannot be held by an int32 x", *d));
            }
            const double t = std::trunc(*d);
            if (!(t >= kInt32Lo && t < kInt32End)) {
                entry_fail(fmt::format("{} is outside int32's range [-2^31, 2^31)", t));
            }
            return;
        }
        const int64_t v = std::get<int64_t>(src);
        if (v < INT32_MIN || v > INT32_MAX) {
            entry_fail(fmt::format("{} is outside int32's range [-2^31, 2^31)", v));
        }
        return;
    }
    const double limit = x_dtype == DataType::BFLOAT16 ? kBf16Max : kF32Max;
    const double f =
        std::holds_alternative<double>(src) ? std::get<double>(src) : static_cast<double>(std::get<int64_t>(src));
    if (std::isfinite(f) && std::fabs(f) > limit) {
        entry_fail(fmt::format("{} is beyond {}'s largest finite value", f, x_dtype));
    }
}

uint64_t entry_volume(const Tensor& t) { return t.logical_shape().volume(); }

// True when `t` (a tensor with an allocated buffer) and `out` share memory.
bool shares_memory(const Tensor& out, const Tensor& t) {
    return entry_volume(t) > 0 && t.memory_config().buffer_type() == out.memory_config().buffer_type() &&
           t.buffer()->address() == out.buffer()->address();  // smuggled-rta-ok: aliasing check, never a runtime arg
}

// The preallocated output (the port's addition; the Python op took none): x's exact spec on x's device, and none
// of the buffers the op reads besides x.
void check_given_output(const Tensor& x, const Tensor& index, const Tensor* src, const Tensor& out) {
    TT_FATAL(is_device_tensor(out), "aten_scatter: output_tensor must be on device");
    TT_FATAL(
        out.tensor_spec() == x.tensor_spec(),
        "aten_scatter: output_tensor spec {} must be x's {}",
        out.tensor_spec(),
        x.tensor_spec());
    TT_FATAL(out.device() == x.device(), "aten_scatter: output_tensor must be on x's device");
    TT_FATAL(!shares_memory(out, index), "aten_scatter: output_tensor must not share the index's buffer");
    TT_FATAL(src == nullptr || !shares_memory(out, *src), "aten_scatter: output_tensor must not share src's buffer");
}

// A Python int src outside [-2^63, 2^64) (held as its float value): torch takes no scalar for it, so the Python op's
// conversion (value_bits) raised OverflowError, once every contract check had passed and only for an index with
// elements (an empty index returned x before converting).
void entry_refuse_beyond_scalar_range(bool src_beyond_scalar_range, const Tensor& index) {
    TT_FATAL(
        !src_beyond_scalar_range || entry_volume(index) == 0,
        "aten_scatter: src is an int outside [-2^63, 2^64), which torch cannot convert to a scalar");
}

Tensor entry_run(
    const Tensor& x,
    int64_t dim,
    const Tensor& index,
    const AtenScatterSource& src,
    const std::string& mode,
    const std::optional<std::string>& reduce,
    bool include_self,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    bool src_beyond_scalar_range) {
    // 1-3: arguments
    AtenScatterMode mode_value = AtenScatterMode::INDEX_COPY;
    if (mode == "scatter") {
        mode_value = AtenScatterMode::SCATTER;
    } else if (mode != "index_copy") {
        entry_fail(fmt::format("mode must be one of ('index_copy', 'scatter'), got '{}'", mode));
    }
    const AtenScatterReduce reduce_value = parse_reduce(reduce);
    // 4: x
    if (!entry_on_device(x)) {
        entry_fail("x must be on device");
    }
    if (x.dtype() != DataType::BFLOAT16 && x.dtype() != DataType::FLOAT32 && x.dtype() != DataType::INT32) {
        entry_fail(fmt::format("x's dtype must be one of (BFLOAT16, FLOAT32, INT32), got {}", x.dtype()));
    }
    // 5: index
    if (!entry_on_device(index)) {
        entry_fail("index must be on device");
    }
    if (index.dtype() != DataType::INT32) {
        entry_fail(fmt::format("index must be int32, got {}", index.dtype()));
    }
    // 6: src kind
    const Tensor* src_tensor = std::get_if<Tensor>(&src);
    if (src_tensor != nullptr) {
        if (src_tensor->dtype() != x.dtype()) {
            entry_fail(fmt::format("src's dtype {} must be x's {}", src_tensor->dtype(), x.dtype()));
        }
        if (!entry_on_device(*src_tensor)) {
            entry_fail("src must be on device");
        }
    } else {
        // 7: number range
        check_number(x.dtype(), src);
    }
    // 8: x rank / sizes
    const auto& x_shape = x.logical_shape();
    const uint32_t rank = x_shape.rank();
    if (rank == 0 || rank > kMaxRank) {
        entry_fail(fmt::format("x's rank must be in [1, {}], got {}", kMaxRank, rank));
    }
    for (uint32_t k = 0; k < rank; ++k) {
        if (x_shape[k] == 0) {
            entry_fail(fmt::format("x has a dim of size 0: {}", x_shape));
        }
    }
    // 9: dim
    const auto srank = static_cast<int64_t>(rank);
    if (dim < -srank || dim >= srank) {
        entry_fail(fmt::format("dim {} is outside [-{}, {})", dim, rank, rank));
    }
    const auto d = static_cast<uint32_t>(dim < 0 ? dim + srank : dim);
    const auto& index_shape = index.logical_shape();
    // 10 / 11: shapes per mode
    if (mode_value == AtenScatterMode::INDEX_COPY) {
        if (index_shape.rank() != 1) {
            entry_fail(fmt::format("index_copy needs a 1-D index, got shape {}", index_shape));
        }
        if (src_tensor != nullptr) {
            const auto& s = src_tensor->logical_shape();
            bool ok = s.rank() == rank;
            for (uint32_t k = 0; ok && k < rank; ++k) {
                ok = s[k] == (k == d ? index_shape[0] : x_shape[k]);
            }
            if (!ok) {
                auto expected = x_shape;
                expected[static_cast<int32_t>(d)] = index_shape[0];
                entry_fail(fmt::format("index_copy's src must have shape {}, got {}", expected, s));
            }
        }
    } else {
        if (index_shape.rank() != rank) {
            entry_fail(fmt::format("scatter needs an index of x's rank {}, got shape {}", rank, index_shape));
        }
        for (uint32_t k = 0; k < rank; ++k) {
            if (k != d && index_shape[k] > x_shape[k]) {
                entry_fail(fmt::format(
                    "scatter's index {} is larger than x {} along a dim other than {}", index_shape, x_shape, d));
            }
        }
        if (src_tensor != nullptr) {
            const auto& s = src_tensor->logical_shape();
            if (s.rank() != rank) {
                entry_fail(fmt::format("scatter needs a src of x's rank {}, got shape {}", rank, s));
            }
            for (uint32_t k = 0; k < rank; ++k) {
                if (s[k] < index_shape[k]) {
                    entry_fail(fmt::format("scatter's src {} is smaller than the index {}", s, index_shape));
                }
            }
        }
    }
    // 12: aliasing (only tensors that hold an allocated buffer)
    const auto x_addr = x.buffer()->address();  // smuggled-rta-ok: aliasing check, never a runtime arg
    if (entry_volume(index) > 0 &&
        index.buffer()->address() == x_addr) {  // smuggled-rta-ok: aliasing check, never a runtime arg
        entry_fail("the index is x's own buffer");
    }
    if (src_tensor != nullptr && entry_volume(*src_tensor) > 0 &&
        src_tensor->buffer()->address() == x_addr) {  // smuggled-rta-ok: aliasing check, never a runtime arg
        entry_fail("src is x's own buffer (overlapping memory)");
    }
    // 13: placement
    if (x.memory_config().is_sharded()) {
        entry_fail("x must be interleaved, not sharded");
    }
    if (index.memory_config().is_sharded()) {
        entry_fail("index must be interleaved, not sharded");
    }
    if (src_tensor != nullptr && src_tensor->memory_config().is_sharded()) {
        entry_fail("src must be interleaved, not sharded");
    }
    if (memory_config.has_value() && *memory_config != x.memory_config()) {
        entry_fail("memory_config must be None or x's own: the op writes x where it is");
    }
    // SUPPORTED: the layout axis (every other axis is fixed by the checks above)
    Layout layout = Layout::TILE;
    if (x.layout() != Layout::TILE) {
        layout = x.layout();
    } else if (index.layout() != Layout::TILE) {
        layout = index.layout();
    } else if (src_tensor != nullptr && src_tensor->layout() != Layout::TILE) {
        layout = src_tensor->layout();
    }
    if (layout != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_scatter: layout={} not in SUPPORTED [TILE]", layout));
    }
    entry_refuse_beyond_scalar_range(src_beyond_scalar_range, index);

    // A given output of x's own buffer is written in place; another one receives a copy of x and the writes go
    // there, leaving x as it was. Either way the op runs on a tensor of x's spec, so the program is the same.
    const Tensor& target = output_tensor.has_value() ? *output_tensor : x;
    if (output_tensor.has_value()) {
        check_given_output(x, index, src_tensor, *output_tensor);
        if (!shares_memory(*output_tensor, x)) {
            ttnn::copy(x, *output_tensor);
        }
    }
    if (entry_volume(index) == 0) {  // an empty index is a no-op: nothing is built or dispatched
        return target;
    }
    const AtenScatterParams params{
        .mode = mode_value,
        .dim = d,
        .reduce = reduce_value,
        .include_self = include_self,
        .src_is_value = src_tensor == nullptr,
        .value_bits = src_tensor == nullptr ? operations::aten_scatter::planner::value_bits_of(x.dtype(), src) : 0u,
    };
    const std::optional<Tensor> src_opt = src_tensor != nullptr ? std::optional<Tensor>(*src_tensor) : std::nullopt;
    return ttnn::prim::aten_scatter(target, index, src_opt, output_tensor, params);
}

}  // namespace

Tensor aten_scatter(
    const Tensor& x,
    int64_t dim,
    const Tensor& index,
    const AtenScatterSource& src,
    const std::string& mode,
    const std::optional<std::string>& reduce,
    bool include_self,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    return entry_run(
        x,
        dim,
        index,
        src,
        mode,
        reduce,
        include_self,
        memory_config,
        output_tensor,
        /*src_beyond_scalar_range=*/false);
}

namespace operations::aten_scatter {

Tensor aten_scatter_int_beyond_scalar_range(
    const Tensor& x,
    int64_t dim,
    const Tensor& index,
    const AtenScatterSource& src,
    const std::string& mode,
    const std::optional<std::string>& reduce,
    bool include_self,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    return entry_run(
        x,
        dim,
        index,
        src,
        mode,
        reduce,
        include_self,
        memory_config,
        output_tensor,
        /*src_beyond_scalar_range=*/true);
}

}  // namespace operations::aten_scatter

}  // namespace ttnn
