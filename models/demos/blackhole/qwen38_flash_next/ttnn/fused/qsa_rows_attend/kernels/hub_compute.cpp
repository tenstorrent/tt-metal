// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend hub compute (32-bit dest): the query tiles, then the largest of the parts' peaks and the reciprocal
// of their weight sums, per query (attend.h folded_element).  Compile-time arg: 0 parts.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "attend.h"
#include "attend_sfpu.h"

using namespace attend;

constexpr uint32_t parts = get_compile_time_arg_val(0), tiles = (parts + 31) / 32, groups = (parts + 3) / 4;

template <bool SUM>
ALWI void fold(uint32_t cb) {
    cb_wait_front(cb, tiles);
    cb_reserve_back(CB_FOLDED, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t i = 0; i < tiles; ++i) {
        copy_tile(cb, i, i);
    }
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, hub_fold, (groups, SUM), 0, VectorMode::None)));
    if constexpr (SUM) {
        recip_tile_init();
        recip_tile(0, VectorMode::None);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_FOLDED);
    pack_tile(0, CB_FOLDED);
    tile_regs_release();
    cb_push_back(CB_FOLDED, 1);
    cb_pop_front(cb, tiles);
}

void kernel_main() {
    compute_kernel_hw_startup(CB_QROWS, CB_QT);
    tilize_init(CB_QROWS, DIM_TILES, CB_QT);
    cb_wait_front(CB_QROWS, DIM_TILES);
    cb_reserve_back(CB_QT, DIM_TILES);
    tilize_block(CB_QROWS, DIM_TILES, CB_QT);
    cb_push_back(CB_QT, DIM_TILES);
    cb_pop_front(CB_QROWS, DIM_TILES);
    tilize_uninit(CB_QROWS, CB_QT);
    fold<false>(CB_PEAKS);
    fold<true>(CB_SUMS);
}
