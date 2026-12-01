// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shard geometry of L1-sharded activations / outputs (port of _l1s.grid_cores, shard_geom, default_out_mc, row_runs).

#pragma once

#include <cstdint>
#include <optional>

#if __has_include(<tt-metalium/vocabulary/core_coord.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/vocabulary/core_coord.hpp>
#else
#include <tt-metalium/core_coord.hpp>
#endif

#include "../bands/bands_program.hpp"  // ShardGeom
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::automatmul::l1s {

// nullopt for an interleaved config; throws (TT_FATAL) on a sharded config automatmul cannot read or write.
std::optional<bands::ShardGeom> shard_geom(
    const tt::tt_metal::MemoryConfig& mc, uint32_t rows_t, uint32_t cols_t, uint32_t th);

// A sharded output config without a shard spec gets tt-metal's DRAM-sharded matmul output layout: width-sharded over
// the first ceil(Nt / wN) grid cores row-major, wN = ceil(Nt / C), C = the input's shard count (all cores when the
// input is interleaved).
tt::tt_metal::MemoryConfig default_out_mc(
    const tt::tt_metal::MemoryConfig& a_mc,
    const tt::tt_metal::MemoryConfig& out_mc,
    uint32_t Kt,
    uint32_t out_Nt,
    uint32_t Mt,
    uint32_t th,
    uint32_t gx,
    uint32_t gy);

}  // namespace ttnn::experimental::prim::automatmul::l1s
