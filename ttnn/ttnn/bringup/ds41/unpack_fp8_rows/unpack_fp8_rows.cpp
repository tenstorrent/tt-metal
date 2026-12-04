// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "unpack_fp8_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "device/kernels/unpack_fp8_rows_args.hpp"
#include "device/unpack_fp8_rows_device_operation_types.hpp"
#include "device/unpack_fp8_rows_device_operation.hpp"

namespace ttnn::bringup::ds41 {

Tensor unpack_fp8_rows(
    const Tensor& rows,
    const Tensor& out,
    int64_t row_lo,
    int64_t row_hi,
    int64_t batch,
    const std::optional<int64_t>& out_row0,
    const std::optional<tt::tt_metal::CoreCoord>& max_grid,
    bool whole_grid,
    bool common_values) {
    using ::ttnn::operations::bringup::ds41::unpack_fp8_rows::UnpackFp8RowsAssertion;
    using ::ttnn::operations::bringup::ds41::unpack_fp8_rows::UnpackFp8RowsParams;
    constexpr int64_t tile_rows = tt::constants::TILE_HEIGHT;

    // The Python asserts, in their order: dtypes / layouts / widths and placement first.
    ::ttnn::operations::bringup::ds41::unpack_fp8_rows::check_support({.rows = rows, .out = out});

    const auto& rs = rows.logical_shape();
    // (Python's rows.shape[-2] fails on a rank-1 tensor.)
    TT_FATAL(rs.rank() >= 2, "unpack_fp8_rows: rows must have rank >= 2, got {}", rs);
    const int64_t r = rs[-2];
    int64_t lead = 1;
    for (size_t i = 0; i + 2 < rs.rank(); ++i) {
        lead *= rs[i];
    }
    const auto& os = out.logical_shape();
    int64_t m = 1;
    for (size_t i = 0; i + 1 < os.rank(); ++i) {
        m *= os[i];
    }
    // Python ints: the range checks see negative values as the Python did (refused as "outside").
    const int64_t first_out_row = out_row0.has_value() ? *out_row0 : row_lo;
    if (!(0 <= batch && batch < lead && 0 <= row_lo && row_lo <= row_hi && row_hi <= r)) {
        throw UnpackFp8RowsAssertion(fmt::format(
            "unpack_fp8_rows: rows [{}, {}) of batch {} outside [{}, .., {}]", row_lo, row_hi, batch, lead, r));
    }
    const int64_t n = row_hi - row_lo;
    if (!(row_lo % tile_rows == 0 && n % tile_rows == 0 && first_out_row % tile_rows == 0)) {
        throw UnpackFp8RowsAssertion(fmt::format(
            "unpack_fp8_rows: whole tile rows only (row_lo {}, row_hi {}, out_row0 {})",
            row_lo,
            row_hi,
            first_out_row));
    }
    if (first_out_row + n > m) {
        throw UnpackFp8RowsAssertion(
            fmt::format("unpack_fp8_rows: out rows [{}, {}) past its {} rows", first_out_row, first_out_row + n, m));
    }
    if (n == 0) {
        return out;
    }
    // (The Python passed a negative first out page on to its runtime-arg patch, which cannot hold it.)
    TT_FATAL(first_out_row >= 0, "unpack_fp8_rows: out_row0 must be >= 0, got {}", first_out_row);
    const auto nbands = static_cast<uint32_t>(n / tile_rows);

    // Python _grid(): the device's compute grid, cut to max_grid (each at least 1).
    auto* device = rows.device();
    TT_FATAL(device != nullptr, "unpack_fp8_rows: rows must be an allocated device tensor");
    const CoreCoord g = device->compute_with_storage_grid_size();
    uint32_t gx = g.x;
    uint32_t gy = g.y;
    if (max_grid.has_value()) {
        gx = std::max<uint32_t>(1, std::min<uint32_t>(g.x, max_grid->x));
        gy = std::max<uint32_t>(1, std::min<uint32_t>(g.y, max_grid->y));
    }
    const uint32_t grid_cores = gx * gy;

    const UnpackFp8RowsParams params{
        .src_page0 = static_cast<uint32_t>((batch * r) + row_lo),
        .out_page0 =
            static_cast<uint32_t>(first_out_row / tile_rows) * (::unpack_fp8_rows::VALUES / tt::constants::TILE_WIDTH),
        .nbands = nbands,
        .grid_x = gx,
        .grid_y = gy,
        .ncores = whole_grid ? grid_cores : std::max<uint32_t>(1, std::min(grid_cores, nbands)),
        .common_values = common_values,
    };
    return ttnn::prim::bringup::ds41::unpack_fp8_rows(rows, out, params);
}

void unpack_fp8_rows_targets(
    const std::vector<Tensor>& rows,
    const std::vector<Tensor>& outs,
    const std::vector<int64_t>& row_los,
    const std::vector<int64_t>& row_his,
    const std::vector<int64_t>& batches,
    const std::vector<int64_t>& out_row0s,
    const std::optional<tt::tt_metal::CoreCoord>& max_grid) {
    using ::ttnn::operations::bringup::ds41::unpack_fp8_rows::MAX_TARGETS;
    using ::ttnn::operations::bringup::ds41::unpack_fp8_rows::UnpackFp8RowsAssertion;
    using ::ttnn::operations::bringup::ds41::unpack_fp8_rows::UnpackFp8RowsParams;
    constexpr int64_t tile_rows = tt::constants::TILE_HEIGHT;
    const std::size_t count = rows.size();
    TT_FATAL(
        count > 0 && outs.size() == count && row_los.size() == count && row_his.size() == count &&
            batches.size() == count && out_row0s.size() == count,
        "unpack_fp8_rows_targets: rows, outs, row_los, row_his, batches and out_row0s need one entry per target (got "
        "{}, {}, {}, {}, {}, {})",
        count,
        outs.size(),
        row_los.size(),
        row_his.size(),
        batches.size(),
        out_row0s.size());
    TT_FATAL(count <= MAX_TARGETS, "unpack_fp8_rows_targets: {} targets, at most {}", count, MAX_TARGETS);
    std::vector<uint32_t> targets;
    targets.reserve(5 * count);
    std::optional<std::size_t> first;
    uint32_t bands = 0;
    std::vector<int64_t> lo_out(count, 0);
    for (std::size_t t = 0; t < count; ++t) {
        ::ttnn::operations::bringup::ds41::unpack_fp8_rows::check_support({.rows = rows[t], .out = outs[t]});
        const auto& rs = rows[t].logical_shape();
        TT_FATAL(rs.rank() >= 2, "unpack_fp8_rows_targets: rows must have rank >= 2, got {}", rs);
        const int64_t r = rs[-2];
        int64_t lead = 1;
        for (size_t i = 0; i + 2 < rs.rank(); ++i) {
            lead *= rs[i];
        }
        const auto& os = outs[t].logical_shape();
        int64_t m = 1;
        for (size_t i = 0; i + 1 < os.rank(); ++i) {
            m *= os[i];
        }
        const int64_t lo = row_los[t], hi = row_his[t], b = batches[t], o0 = out_row0s[t];
        if (!(0 <= b && b < lead && 0 <= lo && lo <= hi && hi <= r)) {
            throw UnpackFp8RowsAssertion(fmt::format(
                "unpack_fp8_rows_targets: target {}: rows [{}, {}) of batch {} outside [{}, .., {}]",
                t,
                lo,
                hi,
                b,
                lead,
                r));
        }
        const int64_t n = hi - lo;
        if (!(lo % tile_rows == 0 && n % tile_rows == 0 && o0 % tile_rows == 0 && o0 >= 0)) {
            throw UnpackFp8RowsAssertion(fmt::format(
                "unpack_fp8_rows_targets: target {}: whole tile rows only (row_lo {}, row_hi {}, out_row0 {})",
                t,
                lo,
                hi,
                o0));
        }
        if (o0 + n > m) {
            throw UnpackFp8RowsAssertion(fmt::format(
                "unpack_fp8_rows_targets: target {}: out rows [{}, {}) past its {} rows", t, o0, o0 + n, m));
        }
        if (n == 0) {
            continue;
        }
        if (!first.has_value()) {
            first = t;
        }
        const std::size_t f = *first;
        TT_FATAL(
            rows[t].tensor_spec() == rows[f].tensor_spec() && rows[t].device() == rows[f].device() &&
                outs[t].device() == rows[f].device(),
            "unpack_fp8_rows_targets: target {} differs from target {} in its rows spec or device (one accessor "
            "serves every target)",
            t,
            f);
        for (std::size_t u = 0; u < t; ++u) {  // overlapping writes of one out would race
            const int64_t nu = row_his[u] - row_los[u];
            TT_FATAL(
                nu == 0 || outs[u].buffer()->address() != outs[t].buffer()->address() || out_row0s[u] + nu <= o0 ||
                    o0 + n <= out_row0s[u],
                "unpack_fp8_rows_targets: targets {} and {} write overlapping out rows",
                u,
                t);
        }
        const auto nb = static_cast<uint32_t>(n / tile_rows);
        targets.insert(
            targets.end(),
            {rows[t].buffer()->address(),
             static_cast<uint32_t>((b * r) + lo),
             nb,
             outs[t].buffer()->address(),
             static_cast<uint32_t>(o0 / tile_rows) * (::unpack_fp8_rows::VALUES / tt::constants::TILE_WIDTH)});
        bands += nb;
    }
    if (!first.has_value()) {
        return;
    }
    auto* device = rows[*first].device();
    TT_FATAL(device != nullptr, "unpack_fp8_rows_targets: rows must be allocated device tensors");
    const CoreCoord g = device->compute_with_storage_grid_size();
    uint32_t gx = g.x;
    uint32_t gy = g.y;
    if (max_grid.has_value()) {
        gx = std::max<uint32_t>(1, std::min<uint32_t>(g.x, max_grid->x));
        gy = std::max<uint32_t>(1, std::min<uint32_t>(g.y, max_grid->y));
    }
    const UnpackFp8RowsParams params{
        .src_page0 = 0,
        .out_page0 = 0,
        .nbands = bands,
        .grid_x = gx,
        .grid_y = gy,
        .ncores = gx * gy,  // (the whole grid: one program for every band count)
        .common_values = true,
        .targets = std::move(targets),
    };
    ttnn::prim::bringup::ds41::unpack_fp8_rows(rows[*first], outs[*first], params);
}

}  // namespace ttnn::bringup::ds41
