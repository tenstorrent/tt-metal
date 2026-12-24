// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#if TRANSPOSE_B
#include "api/compute/transpose.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "../ozaki_sfpu_helpers.hpp"

void kernel_main() {
    constexpr uint32_t num_slices = get_arg(args::num_slices);
    constexpr uint32_t bits_per_slice = get_arg(args::bits_per_slice);
    const uint32_t num_tiles = get_arg(args::num_tiles);

    constexpr uint32_t cb_weight_in = dfb::weight_in;
    constexpr uint32_t cb_slices_out = dfb::slices_out;
    DataflowBuffer weight_in_cb(dfb::weight_in);
    DataflowBuffer slices_out_cb(dfb::slices_out);

    compute_kernel_hw_startup(cb_weight_in, cb_slices_out);
    reconfig_data_format_srca(cb_weight_in);
#if TRANSPOSE_B
    transpose_init(cb_weight_in);
#else
    copy_init(cb_weight_in);
#endif
    pack_reconfig_data_format(cb_slices_out);

    for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        weight_in_cb.wait_front(1);
        slices_out_cb.reserve_back(num_slices);

        tile_regs_acquire();
#if TRANSPOSE_B
        transpose_tile(cb_weight_in, 0, 0);
#else
        copy_tile(cb_weight_in, 0, 0);
#endif
        OZ_COLMAX_BCAST_DST0();
        OZ_POW2_SCALE_DST0();
#if TRANSPOSE_B
        transpose_tile(cb_weight_in, 0, 0);
#else
        copy_tile(cb_weight_in, 0, 0);
#endif
        OZ_SLICE_B_POW2(num_slices, bits_per_slice);
        tile_regs_commit();

        weight_in_cb.pop_front(1);

        tile_regs_wait();
        for (uint32_t slice_idx = 0; slice_idx < num_slices; ++slice_idx) {
            const uint32_t dest_slot = (slice_idx + 1u < num_slices) ? (3u + slice_idx) : 0u;
            pack_tile<true>(dest_slot, cb_slices_out, slice_idx);
        }
        tile_regs_release();

        slices_out_cb.push_back(num_slices);
    }
}
