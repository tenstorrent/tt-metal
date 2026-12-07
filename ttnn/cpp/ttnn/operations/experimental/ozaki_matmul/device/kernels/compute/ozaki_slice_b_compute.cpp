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
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "../ozaki_sfpu_helpers.hpp"

namespace {

FORCE_INLINE void load_weight_tile(uint32_t cb_weight_in, uint32_t tile_idx, uint32_t dst_idx) {
#if TRANSPOSE_B
    transpose_init(cb_weight_in);
    transpose_tile(cb_weight_in, tile_idx, dst_idx);
#else
    copy_init(cb_weight_in);
    copy_tile(cb_weight_in, tile_idx, dst_idx);
#endif
}

template <uint32_t cache_col_in_l1>
FORCE_INLINE void compute_local_colmax_into_dst0(uint32_t cb_weight_in, uint32_t local_k_tiles) {
    if constexpr (cache_col_in_l1 != 0) {
        reconfig_data_format_srca(cb_weight_in);
        load_weight_tile(cb_weight_in, 0, 0);
        abs_tile_init();
        abs_tile(0);

        for (uint32_t k_off = 1; k_off < local_k_tiles; ++k_off) {
            load_weight_tile(cb_weight_in, k_off, 1);
            abs_tile_init();
            abs_tile(1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
    } else {
        cb_wait_front(cb_weight_in, 1);
        reconfig_data_format_srca(cb_weight_in);
        load_weight_tile(cb_weight_in, 0, 0);
        cb_pop_front(cb_weight_in, 1);
        abs_tile_init();
        abs_tile(0);

        for (uint32_t k_off = 1; k_off < local_k_tiles; ++k_off) {
            cb_wait_front(cb_weight_in, 1);
            load_weight_tile(cb_weight_in, 0, 1);
            cb_pop_front(cb_weight_in, 1);
            abs_tile_init();
            abs_tile(1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
    }
    OZ_COLMAX_BCAST_DST0();
}

template <uint32_t cache_col_in_l1, uint32_t num_slices, uint32_t bits_per_slice>
FORCE_INLINE void run_pass2_slice_strip(uint32_t cb_weight_in, uint32_t cb_slices_out, uint32_t local_k_tiles) {
    for (uint32_t k_off = 0; k_off < local_k_tiles; ++k_off) {
        if constexpr (cache_col_in_l1 == 0) {
            cb_wait_front(cb_weight_in, 1);
        }
        cb_reserve_back(cb_slices_out, num_slices);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_weight_in);

        uint32_t input_tile_idx = 0;
        if constexpr (cache_col_in_l1 != 0) {
            input_tile_idx = k_off;
        }
        load_weight_tile(cb_weight_in, input_tile_idx, 0);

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

        if (k_off + 1 < local_k_tiles) {
            PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
        } else {
            tile_regs_release();
        }
        cb_push_back(cb_slices_out, num_slices);
        if constexpr (cache_col_in_l1 == 0) {
            cb_pop_front(cb_weight_in, 1);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t num_slices = get_compile_time_arg_val(1);
    constexpr uint32_t bits_per_slice = get_compile_time_arg_val(2);
    constexpr uint32_t cache_col_in_l1 = get_compile_time_arg_val(3);
    constexpr uint32_t k_splits = get_compile_time_arg_val(4);

    constexpr uint32_t cb_weight_in = 0;
    constexpr uint32_t cb_slices_out = 16;

    compute_kernel_hw_startup(cb_weight_in, cb_slices_out);
    pack_reconfig_data_format(cb_slices_out);

#if SPLIT_K
    constexpr uint32_t cb_colmax_local = 1;
    constexpr uint32_t cb_colmax_gather = 2;
    constexpr uint32_t cb_colmax_global = 3;

    const uint32_t local_k_tiles = get_arg_val<uint32_t>(0);
    const uint32_t split_idx = get_arg_val<uint32_t>(1);

    if constexpr (cache_col_in_l1 != 0) {
        cb_wait_front(cb_weight_in, local_k_tiles);
    }

    // Pass 1: local per-column max over [k_start, k_start + local_k_tiles).
    tile_regs_acquire();
    compute_local_colmax_into_dst0<cache_col_in_l1>(cb_weight_in, local_k_tiles);

    if (split_idx == 0) {
        // Leader: reduce all workers' local colmax tiles into DEST[0], compute pow2 scales,
        // and pack global colmax (DEST[0]) for broadcast while keeping DEST[1..2] resident.
        cb_wait_front(cb_colmax_gather, k_splits - 1);
        reconfig_data_format_srca(cb_colmax_gather);
        for (uint32_t p = 0; p < k_splits - 1; ++p) {
            copy_init(cb_colmax_gather);
            copy_tile(cb_colmax_gather, p, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
        cb_pop_front(cb_colmax_gather, k_splits - 1);

        OZ_POW2_SCALE_DST0();
        tile_regs_commit();
        tile_regs_wait();

        cb_reserve_back(cb_colmax_global, 1);
        pack_reconfig_data_format(cb_colmax_global);
        pack_tile<true>(0, cb_colmax_global, 0);
        cb_push_back(cb_colmax_global, 1);

        // Release DEST without clearing so DEST[1] (inv_scale) and DEST[2] (scale) stay resident for Pass 2.
        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
    } else {
        // Worker: pack local colmax for leader, then receive global colmax and compute DEST[1..2].
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_colmax_local, 1);
        pack_reconfig_data_format(cb_colmax_local);
        pack_tile<true>(0, cb_colmax_local, 0);
        tile_regs_release();
        cb_push_back(cb_colmax_local, 1);

        cb_wait_front(cb_colmax_global, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_colmax_global);
        copy_init(cb_colmax_global);
        copy_tile(cb_colmax_global, 0, 0);
        OZ_POW2_SCALE_DST0();
        tile_regs_commit();
        tile_regs_wait();
        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
        cb_pop_front(cb_colmax_global, 1);
    }

    // Pass 2: slice our local K-strip using the global per-column pow2 scales in DEST[1..2].
    run_pass2_slice_strip<cache_col_in_l1, num_slices, bits_per_slice>(cb_weight_in, cb_slices_out, local_k_tiles);

    if constexpr (cache_col_in_l1 != 0) {
        cb_pop_front(cb_weight_in, local_k_tiles);
    }
#else
    (void)k_splits;
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(0);
    for (uint32_t col_idx = 0; col_idx < num_col_tiles; ++col_idx) {
        if constexpr (cache_col_in_l1 != 0) {
            cb_wait_front(cb_weight_in, k_tiles);
        }

        // Pass 1: per-column max of |B| across all k_tiles -> inv_scale (DEST[1]), scale (DEST[2]).
        tile_regs_acquire();
        compute_local_colmax_into_dst0<cache_col_in_l1>(cb_weight_in, k_tiles);
        OZ_POW2_SCALE_DST0();
        tile_regs_commit();
        tile_regs_wait();
        // Release DEST without clearing so DEST[1] (inv_scale) and DEST[2] (scale) stay resident for Pass 2.
        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));

        // Pass 2: slice each tile into `num_slices` `bits_per_slice`-bit slices with scale folded back in.
        run_pass2_slice_strip<cache_col_in_l1, num_slices, bits_per_slice>(cb_weight_in, cb_slices_out, k_tiles);

        if constexpr (cache_col_in_l1 != 0) {
            cb_pop_front(cb_weight_in, k_tiles);
        }
    }
#endif
}
