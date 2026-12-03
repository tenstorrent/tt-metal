// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "bfp_pack.hpp"

#include <algorithm>

#include "device/bfp_pack_device_operation.hpp"

namespace ttnn::bringup::ds41 {

namespace {

using namespace ::ttnn::operations::bringup::ds41::bfp_pack;

// The compute grid the op uses: the device's, cut to max_grid (a Galaxy's cap; default the whole grid).
std::pair<uint32_t, uint32_t> grid(const Tensor& t, const std::optional<CoreCoord>& max_grid) {
    const CoreCoord g = t.device()->compute_with_storage_grid_size();
    if (!max_grid.has_value()) {
        return {static_cast<uint32_t>(g.x), static_cast<uint32_t>(g.y)};
    }
    return {
        std::max<uint32_t>(1u, std::min<uint32_t>(g.x, max_grid->x)),
        std::max<uint32_t>(1u, std::min<uint32_t>(g.y, max_grid->y))};
}

}  // namespace

std::optional<Tensor> ckv_bfp4(
    const Tensor& ckv,
    const Tensor& rows,
    uint32_t row0,
    bool rounded,
    const std::optional<DataType>& dtype,
    bool blocks,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& prefix,
    bool compact,
    const std::optional<CoreCoord>& max_grid) {
    const DataType dt = dtype.value_or(DataType::BFLOAT4_B);
    TT_FATAL(dt == DataType::BFLOAT4_B || dt == DataType::BFLOAT8_B, "ckv_bfp4: dtype must be bfloat4_b or bfloat8_b");
    TT_FATAL(!blocks || dt == DataType::BFLOAT8_B, "ckv_bfp4: blocks: bfloat8_b only");
    const auto [gx, gy] = grid(ckv, max_grid);
    const CkvBfp4Params params{
        .row0 = row0,
        .dtype = dt,
        .blocks = blocks,
        .rounded = rounded,
        .compact = compact,
        .grid_x = gx,
        .grid_y = gy,
        .rounded_memory_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG),
    };
    Tensor out = ttnn::prim::bringup::ds41::ckv_bfp4(ckv, rows, prefix, params);
    if (!rounded) {
        return std::nullopt;
    }
    return out;
}

Tensor bfp_round(
    const Tensor& x,
    const std::optional<DataType>& dtype,
    const std::optional<Tensor>& out,
    uint32_t row0,
    const std::optional<MemoryConfig>& memory_config,
    bool compact,
    const std::optional<CoreCoord>& max_grid) {
    const DataType dt = dtype.value_or(out.has_value() ? out->dtype() : DataType::BFLOAT4_B);
    uint32_t page0 = 0;
    if (out.has_value()) {
        TT_FATAL(row0 % 32 == 0, "bfp_round: row0 {} a multiple of 32", row0);
        page0 = (row0 / 32) * (static_cast<uint32_t>(x.logical_shape()[-1]) / 32);
    } else {
        TT_FATAL(row0 == 0, "bfp_round: row0 {} without out", row0);
    }
    const auto [gx, gy] = grid(x, max_grid);
    const BfpRoundParams params{
        .page0 = page0,
        .dtype = dt,
        .compact = compact,
        .grid_x = gx,
        .grid_y = gy,
        .memory_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG),
    };
    return ttnn::prim::bringup::ds41::bfp_round(x, out, params);
}

}  // namespace ttnn::bringup::ds41
