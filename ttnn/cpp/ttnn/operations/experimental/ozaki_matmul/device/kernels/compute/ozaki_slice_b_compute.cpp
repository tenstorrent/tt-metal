// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "../ozaki_sfpu_helpers.hpp"

void kernel_main() {
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(0);
    if (num_col_tiles == 0) {
        return;
    }

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t num_slices = get_compile_time_arg_val(1);
    constexpr uint32_t bits_per_slice = get_compile_time_arg_val(2);
    constexpr uint32_t cache_col_in_l1 = get_compile_time_arg_val(3);

    constexpr uint32_t cb_weight_in = 0;
    constexpr uint32_t cb_slices_out = 16;

    compute_kernel_hw_startup(cb_weight_in, cb_slices_out);
    pack_reconfig_data_format(cb_slices_out);

    for (uint32_t col_idx = 0; col_idx < num_col_tiles; ++col_idx) {
        if constexpr (cache_col_in_l1 != 0) {
            cb_wait_front(cb_weight_in, k_tiles);
        }

        // Pass 1: per-column max of |B| across all k_tiles -> exact power-of-two inv_scale (DEST[1]), scale (DEST[2]).
        tile_regs_acquire();
        if constexpr (cache_col_in_l1 != 0) {
            reconfig_data_format_srca(cb_weight_in);
            copy_init(cb_weight_in);
            copy_tile(cb_weight_in, 0, 0);
            abs_tile_init();
            abs_tile(0);

            for (uint32_t k_tile = 1; k_tile < k_tiles; ++k_tile) {
                copy_init(cb_weight_in);
                copy_tile(cb_weight_in, k_tile, 1);
                abs_tile_init();
                abs_tile(1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
        } else {
            cb_wait_front(cb_weight_in, 1);
            reconfig_data_format_srca(cb_weight_in);
            copy_init(cb_weight_in);
            copy_tile(cb_weight_in, 0, 0);
            cb_pop_front(cb_weight_in, 1);
            abs_tile_init();
            abs_tile(0);

            for (uint32_t k_tile = 1; k_tile < k_tiles; ++k_tile) {
                cb_wait_front(cb_weight_in, 1);
                copy_init(cb_weight_in);
                copy_tile(cb_weight_in, 0, 1);
                cb_pop_front(cb_weight_in, 1);
                abs_tile_init();
                abs_tile(1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
        }
        OZ_COLMAX_BCAST_DST0();
        OZ_POW2_SCALE_DST0();
        tile_regs_commit();
        tile_regs_wait();
        // Release DEST without clearing so DEST[1] (inv_scale) and DEST[2] (scale) stay resident for Pass 2.
        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));

        // Pass 2: slice each tile into `num_slices` `bits_per_slice`-bit slices with scale folded back in, pack as bf16.
        for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
            if constexpr (cache_col_in_l1 == 0) {
                cb_wait_front(cb_weight_in, 1);
            }
            cb_reserve_back(cb_slices_out, num_slices);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_weight_in);
            copy_init(cb_weight_in);

            uint32_t input_tile_idx = 0;
            if constexpr (cache_col_in_l1 != 0) {
                input_tile_idx = k_tile;
            }
            copy_tile(cb_weight_in, input_tile_idx, 0);

            OZ_SLICE_B_POW2(num_slices, bits_per_slice);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_slices_out);

            for (uint32_t slice_idx = 0; slice_idx < num_slices; ++slice_idx) {
                uint32_t dest_slot = 0;
                if (slice_idx + 1 < num_slices) {
                    dest_slot = 3 + slice_idx;
                }
                pack_tile<true>(dest_slot, cb_slices_out, slice_idx);
            }

            if (k_tile + 1 < k_tiles) {
                PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
            } else {
                tile_regs_release();
            }
            cb_push_back(cb_slices_out, num_slices);
            if constexpr (cache_col_in_l1 == 0) {
                cb_pop_front(cb_weight_in, 1);
            }
        }

        if constexpr (cache_col_in_l1 != 0) {
            cb_pop_front(cb_weight_in, k_tiles);
        }
    }
}
