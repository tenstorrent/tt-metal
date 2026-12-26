// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// vocab_argmax scan core, compute: the elementwise maximum of the core's tiles (bf16 in and out: exact).
// Compile-time args: 0 rows. Runtime args: 0 core, 1 first tile, 2 tiles.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

using namespace ckernel;

constexpr uint32_t cb_tiles = 0, cb_max = 1;
constexpr int iterations = 2 * ((get_compile_time_arg_val(0) + 3) / 4);  // four rows per two iterations of a face

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(cb_tiles, cb_tiles, cb_max);
    copy_init(cb_tiles);
    binary_max_tile_init();
    cb_wait_front(cb_tiles, count);
    tile_regs_acquire();
    copy_tile(cb_tiles, 0, 0);
    for (uint32_t t = 1; t < count; ++t) {
        copy_tile(cb_tiles, t, 1);
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binary_max_min,
            (true /* IS_MAX */, iterations),
            0,
            1,
            0,
            VectorMode::R)));
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_max, 1);
    pack_tile(0, cb_max);
    tile_regs_release();
    cb_push_back(cb_max, 1);
}
