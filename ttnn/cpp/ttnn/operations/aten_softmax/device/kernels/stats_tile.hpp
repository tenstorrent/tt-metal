// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// load_stats_tile — put a line's statistic (max, normalizer) into a DEST slot, shaped to the line's elements, for
// the op's own DEST windows (exp_lane_sum_lines, emit_lines). Where a line's statistic lives depends on dim_kind:
//   last         one value per tile row, column 0 of a REDUCE_ROW tile  -> broadcast along rows    (BroadcastType::COL)
//   second_last  one value per tile column, row 0 of a REDUCE_COL tile  -> broadcast down columns  (BroadcastType::ROW)
//   outer        one value per element, a whole elementwise-fold tile   -> plain copy             (BroadcastType::NONE)
// float32 stats CBs are tagged UnpackToDestFp32 on the host, so both paths land in DEST without SrcA truncation.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/bcast_col_top.hpp"

namespace aten_softmax {

template <BroadcastType bcast, uint32_t cb>
ALWI void load_stats_tile(uint32_t tile, uint32_t slot) {
    reconfig_data_format_srca(cb);
    if constexpr (bcast == BroadcastType::NONE) {
        copy_init(cb);
        copy_tile(cb, tile, slot);
    } else {
        unary_bcast_init<bcast>(cb);
        unary_bcast<bcast>(cb, tile, slot);
    }
}

// Perf 2 (face_scoped_unpack_pack): a line whose valid rows are 0..H-1 (H <= 16) needs its COL-broadcast statistic in
// those rows only (bcast_col_top.hpp: faces 0, 1, rows 0..top_rows(H)-1); every other case the stock load.
template <BroadcastType bcast, uint32_t cb, uint32_t H>
ALWI void load_stats_tile_rows(uint32_t tile, uint32_t slot) {
    if constexpr (bcast == BroadcastType::COL && stats_bcast::top_rows(H) < 32) {
        reconfig_data_format_srca(cb);
        stats_bcast::bcast_col_top_init<stats_bcast::top_rows(H)>(cb);
        stats_bcast::bcast_col_top<stats_bcast::top_rows(H)>(cb, tile, slot);
    } else {
        load_stats_tile<bcast, cb>(tile, slot);
    }
}

}  // namespace aten_softmax
