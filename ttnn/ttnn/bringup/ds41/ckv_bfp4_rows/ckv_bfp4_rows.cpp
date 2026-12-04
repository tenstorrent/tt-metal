// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ckv_bfp4_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "device/ckv_bfp4_rows_device_operation.hpp"

namespace ttnn::bringup::ds41 {

void ckv_bfp4_rows(
    const Tensor& src,
    const Tensor& rows,
    uint32_t src_row0,
    uint32_t n,
    uint32_t row0,
    const std::optional<CoreCoord>& max_grid,
    const std::optional<Tensor>& output_tensor) {
    using namespace ::ttnn::operations::bringup::ds41::ckv_bfp4_rows;
    // The Python's asserts, in its order, before anything is allocated or launched.
    check_support(src, rows, src_row0, n, row0);
    if (n == 0) {
        return;
    }
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    uint32_t gx = grid.x;
    uint32_t gy = grid.y;
    if (max_grid.has_value()) {
        gx = std::max<uint32_t>(1u, std::min<uint32_t>(grid.x, max_grid->x));
        gy = std::max<uint32_t>(1u, std::min<uint32_t>(grid.y, max_grid->y));
    }
    const CkvBfp4RowsParams params{
        .src_row0 = src_row0,
        .num_bands = n / tt::constants::TILE_HEIGHT,
        .row0 = row0,
        .grid_x = gx,
        .grid_y = gy,
    };
    ttnn::prim::bringup::ds41::ckv_bfp4_rows(src, rows, output_tensor, params);
}

void ckv_bfp4_rows_targets(
    const std::vector<Tensor>& srcs,
    const std::vector<Tensor>& rows,
    const std::vector<uint32_t>& src_row0s,
    const std::vector<uint32_t>& ns,
    const std::vector<uint32_t>& row0s,
    const std::optional<CoreCoord>& max_grid) {
    using namespace ::ttnn::operations::bringup::ds41::ckv_bfp4_rows;
    const std::size_t count = srcs.size();
    TT_FATAL(
        count > 0 && rows.size() == count && src_row0s.size() == count && ns.size() == count && row0s.size() == count,
        "ckv_bfp4_rows_targets: srcs, rows, src_row0s, ns and row0s need one entry per target (got {}, {}, {}, {}, {})",
        count,
        rows.size(),
        src_row0s.size(),
        ns.size(),
        row0s.size());
    TT_FATAL(count <= MAX_TARGETS, "ckv_bfp4_rows_targets: {} targets, at most {}", count, MAX_TARGETS);
    std::vector<uint32_t> targets;
    targets.reserve(TARGET_FIELDS * count);
    std::optional<std::size_t> first;
    uint32_t bands = 0;
    for (std::size_t t = 0; t < count; ++t) {
        check_support(srcs[t], rows[t], src_row0s[t], ns[t], row0s[t]);
        if (ns[t] == 0) {
            continue;
        }
        if (!first.has_value()) {
            first = t;
        }
        const std::size_t f = *first;
        TT_FATAL(
            srcs[t].tensor_spec() == srcs[f].tensor_spec() && rows[t].tensor_spec() == rows[f].tensor_spec() &&
                srcs[t].device() == srcs[f].device() && rows[t].device() == srcs[f].device(),
            "ckv_bfp4_rows_targets: target {} differs from target {} in a src or record-table spec or device (one "
            "accessor each serves every target)",
            t,
            f);
        for (std::size_t u = 0; u < t; ++u) {  // overlapping writes of one table would race
            TT_FATAL(
                ns[u] == 0 || rows[u].buffer()->address() != rows[t].buffer()->address() ||
                    row0s[u] + ns[u] <= row0s[t] || row0s[t] + ns[t] <= row0s[u],
                "ckv_bfp4_rows_targets: targets {} and {} write overlapping record rows",
                u,
                t);
        }
        const uint32_t nb = ns[t] / tt::constants::TILE_HEIGHT;
        targets.insert(
            targets.end(), {srcs[t].buffer()->address(), src_row0s[t], nb, rows[t].buffer()->address(), row0s[t]});
        bands += nb;
    }
    if (!first.has_value()) {
        return;
    }
    const Tensor& src = srcs[*first];
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    uint32_t gx = grid.x;
    uint32_t gy = grid.y;
    if (max_grid.has_value()) {
        gx = std::max<uint32_t>(1u, std::min<uint32_t>(grid.x, max_grid->x));
        gy = std::max<uint32_t>(1u, std::min<uint32_t>(grid.y, max_grid->y));
    }
    const CkvBfp4RowsParams params{
        .src_row0 = 0,
        .num_bands = bands,
        .row0 = 0,
        .grid_x = gx,
        .grid_y = gy,
        .targets = std::move(targets),
    };
    ttnn::prim::bringup::ds41::ckv_bfp4_rows(src, rows[*first], std::nullopt, params);
}

}  // namespace ttnn::bringup::ds41
