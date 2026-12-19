// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Maximum pass of the full-vocab sampler (models/common/sampling/tt_gumbel.py), one noise core: the elementwise
// maximum of this core's logits tiles 0 .. n - 2 (every column a real id), then tile n - 1 as is (its padded
// columns must not count), both packed as FP32 to cb_out. The writer scans these one or two tiles for the maximum
// of every row; the pick kernel turns the maxima of all cores and shards into the reference tile the noise pass
// subtracts. The maximum only selects values (SFPU min/max swap), so it is exact.
//
// compile-time args: [cb_in, cb_out]; runtime args: [n_tiles]

#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    const uint32_t n_tiles = get_arg_val<uint32_t>(0);
    if (n_tiles == 0) {
        return;
    }
    constexpr uint32_t dst_max = 0;
    constexpr uint32_t dst_tile = 1;

    CircularBuffer in(cb_in);
    CircularBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);

    if (n_tiles > 1) {
        tile_regs_acquire();
        for (uint32_t i = 0; i + 1 < n_tiles; ++i) {
            in.wait_front(1);
            copy_init(cb_in);
            copy_tile(cb_in, 0, i == 0 ? dst_max : dst_tile);
            in.pop_front(1);
            if (i > 0) {
                binary_max_tile_init();
                binary_max_tile(dst_max, dst_tile, dst_max);
            }
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(dst_max, cb_out);
        tile_regs_release();
        out.push_back(1);
    }

    in.wait_front(1);
    tile_regs_acquire();
    copy_init(cb_in);
    copy_tile(cb_in, 0, dst_max);
    tile_regs_commit();
    in.pop_front(1);
    out.reserve_back(1);
    tile_regs_wait();
    pack_tile(dst_max, cb_out);
    tile_regs_release();
    out.push_back(1);
}
