// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Sum of the 32 columns of the fp32 dest tile D_ACC into its column 0, pairwise: transpose (exact 32-bit), rows
// 16-31 added onto 0-15, 8-15 onto 0-7, ... (raw row copies to the scratch tile D_T + SFPU adds), transpose back.
// The other columns are not meaningful afterwards.
#pragma once

#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/dataflow/circular_buffer.h"

template <uint32_t D_ACC, uint32_t D_T>
FORCE_INLINE void fold_lanes() {
    auto add = [] {
        add_binary_tile_init();
        add_binary_tile(D_ACC, D_T, D_ACC);
    };
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(D_ACC);
    copy_dest_values_init();
    for (uint32_t band = 0; band < 4; ++band) {
        copy_dest_rows(D_T, band, D_ACC, band + 4);  // rows 16-31 -> 0-15
    }
    add();
    copy_dest_values_init();
    copy_dest_rows(D_T, 0, D_ACC, 2);  // rows 8-15 -> 0-7
    copy_dest_rows(D_T, 1, D_ACC, 3);
    add();
    copy_dest_values_init();
    copy_dest_rows(D_T, 0, D_ACC, 1);  // rows 4-7 -> 0-3
    add();
    copy_dest_values_init();
    copy_dest_row(D_T, 0, D_ACC, 2);  // rows 2-3 -> 0-1
    copy_dest_row(D_T, 1, D_ACC, 3);
    add();
    copy_dest_values_init();
    copy_dest_row(D_T, 0, D_ACC, 1);  // row 1 -> 0
    add();
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(D_ACC);
}

// mHC statistics finish: the NQ chunks' U fp32 partial tiles (CB_P, U per chunk) summed in chunk order into dest
// 0 .. U-1 (unpack-to-dest copies, SFPU adds; dest U is scratch), then tile 0's lanes folded (the row's sum of
// squares).
template <uint32_t CB_P, uint32_t NQ, uint32_t U>
FORCE_INLINE void sum_partials() {
    CircularBuffer cbp(CB_P);
    for (uint32_t q = 0; q < NQ; ++q) {
        cbp.wait_front(U);
        for (uint32_t i = 0; i < U; ++i) {
            copy_init(CB_P);
            copy_tile(CB_P, i, q == 0 ? i : U);
            if (q != 0) {
                add_binary_tile_init();
                add_binary_tile(i, U, i);
            }
        }
        cbp.pop_front(U);
    }
    fold_lanes<0, U>();
}
