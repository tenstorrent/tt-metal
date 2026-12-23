// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#if TRANSPOSE_B
#include "api/compute/transpose.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/ozaki.h"

void kernel_main() {
    constexpr uint32_t num_slices = get_compile_time_arg_val(0);
    constexpr uint32_t bits_per_slice = get_compile_time_arg_val(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_weight_in = 0;
    constexpr uint32_t cb_slices_out = 16;

    compute_kernel_hw_startup(cb_weight_in, cb_slices_out);
    reconfig_data_format_srca(cb_weight_in);
#if TRANSPOSE_B
    transpose_init(cb_weight_in);
#else
    copy_init(cb_weight_in);
#endif
    pack_reconfig_data_format(cb_slices_out);

    for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        cb_wait_front(cb_weight_in, 1);
        cb_reserve_back(cb_slices_out, num_slices);

        tile_regs_acquire();
#if TRANSPOSE_B
        transpose_tile(cb_weight_in, 0, 0);
#else
        copy_tile(cb_weight_in, 0, 0);
#endif
        ozaki_colmax_abs_bcast_dst0();
        ozaki_pow2_col_scale_from_dst0();
#if TRANSPOSE_B
        transpose_tile(cb_weight_in, 0, 0);
#else
        copy_tile(cb_weight_in, 0, 0);
#endif
        ozaki_slice_b_pow2_tile<num_slices, bits_per_slice>();
        tile_regs_commit();

        cb_pop_front(cb_weight_in, 1);

        tile_regs_wait();
        for (uint32_t slice_idx = 0; slice_idx < num_slices; ++slice_idx) {
            const uint32_t dest_slot = (slice_idx + 1u < num_slices) ? (3u + slice_idx) : 0u;
            pack_tile<true>(dest_slot, cb_slices_out, slice_idx);
        }
        tile_regs_release();

        cb_push_back(cb_slices_out, num_slices);
    }
}
