// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "l1s_geometry.hpp"

#include <tt_stl/assert.hpp>

namespace ttnn::experimental::prim::automatmul::l1s {

using namespace tt::tt_metal;

namespace {

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

std::vector<Core> grid_cores(const CoreRangeSet& crs, bool row_major) {
    std::vector<Core> out;
    for (const auto& r : crs.ranges()) {
        if (row_major) {
            for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                    out.emplace_back(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                }
            }
        } else {
            for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                    out.emplace_back(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                }
            }
        }
    }
    return out;
}

}  // namespace

std::optional<bands::ShardGeom> shard_geom(const MemoryConfig& mc, uint32_t rows_t, uint32_t cols_t, uint32_t th) {
    const auto lay = mc.memory_layout();
    if (lay == TensorMemoryLayout::INTERLEAVED) {
        return std::nullopt;
    }
    TT_FATAL(mc.shard_spec().has_value(), "automatmul: sharded memory config without a shard spec");
    const auto& ss = *mc.shard_spec();
    const uint32_t sh = ss.shape[0], sw = ss.shape[1];
    TT_FATAL(sh % th == 0 && sw % 32 == 0, "automatmul: shard shape not whole {}x32 tiles", th);
    bands::ShardGeom g;
    g.mh = sh / th;
    g.kw = sw / 32;
    const bool row_major = ss.orientation == ShardOrientation::ROW_MAJOR;
    std::vector<Core> cores = grid_cores(ss.grid, row_major);
    if (lay == TensorMemoryLayout::WIDTH_SHARDED) {
        g.nrow = 1;
        g.ncol = cdiv(cols_t, g.kw);
        TT_FATAL(g.mh >= rows_t, "automatmul: width-sharded shard height {} tiles < tensor height {}", g.mh, rows_t);
    } else if (lay == TensorMemoryLayout::HEIGHT_SHARDED) {
        g.nrow = cdiv(rows_t, g.mh);
        g.ncol = 1;
        TT_FATAL(g.kw >= cols_t, "automatmul: height-sharded shard width {} tiles < tensor width {}", g.kw, cols_t);
    } else if (lay == TensorMemoryLayout::BLOCK_SHARDED) {
        g.nrow = cdiv(rows_t, g.mh);
        g.ncol = cdiv(cols_t, g.kw);
        const auto bb = ss.grid.bounding_box();
        const uint32_t gx = bb.end_coord.x - bb.start_coord.x + 1, gy = bb.end_coord.y - bb.start_coord.y + 1;
        // ROW_MAJOR: shard (r, q) on grid core (x0 + q, y0 + r); COL_MAJOR (tt-metal's transpose_mcast layout, NAT
        // 2026-12-04): the shard rows run along x, shard (r, q) on (x0 + r, y0 + q)
        TT_FATAL(row_major ? (g.ncol <= gx && g.nrow <= gy) : (g.nrow <= gx && g.ncol <= gy),
                 "automatmul: block-sharded grid smaller than the shard grid");
        cores.clear();
        for (uint32_t r = 0; r < g.nrow; ++r) {
            for (uint32_t q = 0; q < g.ncol; ++q) {
                cores.emplace_back(bb.start_coord.x + (row_major ? q : r), bb.start_coord.y + (row_major ? r : q));
            }
        }
    } else {
        TT_THROW("automatmul: unsupported memory layout");
    }
    g.nsh = g.nrow * g.ncol;
    TT_FATAL(g.nsh <= cores.size(), "automatmul: {} shards need more cores than the grid has ({})", g.nsh, cores.size());
    g.cores.assign(cores.begin(), cores.begin() + g.nsh);
    return g;
}

MemoryConfig default_out_mc(
    const MemoryConfig& a_mc,
    const MemoryConfig& out_mc,
    uint32_t Kt,
    uint32_t out_Nt,
    uint32_t Mt,
    uint32_t th,
    uint32_t gx,
    uint32_t gy) {
    if (out_mc.shard_spec().has_value()) {
        return out_mc;
    }
    TT_FATAL(
        out_mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "automatmul: a sharded output memory config needs a shard spec (only width-sharded is derived)");
    const uint32_t C = a_mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED
                           ? cdiv(Kt, a_mc.shard_spec()->shape[1] / 32)
                           : gx * gy;
    const uint32_t wN = cdiv(out_Nt, C);
    const uint32_t n = cdiv(out_Nt, wN);
    std::vector<CoreRange> runs;  // one x-run per row, row-major
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = i % gx, y = i / gx;
        if (!runs.empty() && runs.back().end_coord.y == y && runs.back().end_coord.x + 1 == x) {
            runs.back() = CoreRange(runs.back().start_coord, CoreCoord{x, y});
        } else {
            runs.emplace_back(CoreCoord{x, y}, CoreCoord{x, y});
        }
    }
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        out_mc.buffer_type(),
        ShardSpec(CoreRangeSet(runs), {Mt * th, wN * 32}, ShardOrientation::ROW_MAJOR));
}

}  // namespace ttnn::experimental::prim::automatmul::l1s
