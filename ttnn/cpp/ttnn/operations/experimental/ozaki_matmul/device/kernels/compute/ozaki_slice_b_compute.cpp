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
    const uint32_t ncols = get_arg_val<uint32_t>(0);
    if (ncols == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NS = get_compile_time_arg_val(1);
    constexpr uint32_t BITS = get_compile_time_arg_val(2);
    constexpr uint32_t CACHE_L1 = get_compile_time_arg_val(3);
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;

    compute_kernel_hw_startup(cb_in, cb_out);
    pack_reconfig_data_format(cb_out);

    for (uint32_t ci = 0; ci < ncols; ++ci) {
        if constexpr (CACHE_L1 != 0) {
            cb_wait_front(cb_in, Kt);
        }

        // Pass 1: per-column max of |B| across all Kt tiles -> exact power-of-two inv_sb (dst 1), sb (dst 2).
        tile_regs_acquire();
        if constexpr (CACHE_L1 != 0) {
            reconfig_data_format_srca(cb_in);
            copy_init(cb_in);
            copy_tile(cb_in, 0, 0);
            abs_tile_init();
            abs_tile(0);
            for (uint32_t kt = 1; kt < Kt; ++kt) {
                copy_init(cb_in);
                copy_tile(cb_in, kt, 1);
                abs_tile_init();
                abs_tile(1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
        } else {
            cb_wait_front(cb_in, 1);
            reconfig_data_format_srca(cb_in);
            copy_init(cb_in);
            copy_tile(cb_in, 0, 0);
            cb_pop_front(cb_in, 1);
            abs_tile_init();
            abs_tile(0);
            for (uint32_t kt = 1; kt < Kt; ++kt) {
                cb_wait_front(cb_in, 1);
                copy_init(cb_in);
                copy_tile(cb_in, 0, 1);
                cb_pop_front(cb_in, 1);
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
        // Release DEST without clearing so dst[1] (inv_sb) and dst[2] (sb) remain resident for Pass 2.
        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));

        // Pass 2: slice each tile into NS BITS-bit slices with sb folded back in, pack as bfloat16.
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            if constexpr (CACHE_L1 == 0) {
                cb_wait_front(cb_in, 1);
            }
            cb_reserve_back(cb_out, NS);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_in);
            copy_init(cb_in);
            copy_tile(cb_in, (CACHE_L1 != 0) ? kt : 0, 0);
            OZ_SLICE_B_POW2(NS, BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            for (uint32_t j = 0; j < NS; ++j) {
                pack_tile<true>((j + 1 < NS) ? (3 + j) : 0, cb_out, j);
            }
            if (kt + 1 < Kt) {
                PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
            } else {
                tile_regs_release();
            }
            cb_push_back(cb_out, NS);
            if constexpr (CACHE_L1 == 0) {
                cb_pop_front(cb_in, 1);
            }
        }

        if constexpr (CACHE_L1 != 0) {
            cb_pop_front(cb_in, Kt);
        }
    }
}
