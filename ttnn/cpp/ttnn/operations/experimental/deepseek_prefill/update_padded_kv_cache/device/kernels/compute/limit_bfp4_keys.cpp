// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// BF16 tiles of index keys -> BFP4 tiles, clamped and rounded to nearest even (bfp4_key_limit_sfpu.hpp).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/compute/bfp4_key_limit_sfpu.hpp"

void kernel_main() {
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(1);
    constexpr uint32_t limit_bits = get_compile_time_arg_val(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in_id, cb_out_id);
    copy_init(cb_in_id);
    bfp4_key_limit_tile_init();
    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_out(cb_out_id);

    for (uint32_t tile = 0; tile < num_tiles; ++tile) {
        cb_in.wait_front(1);
        tile_regs_acquire();
        copy_tile(cb_in_id, 0, 0);
        bfp4_key_limit_tile<limit_bits>(0);
        tile_regs_commit();
        cb_in.pop_front(1);

        cb_out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out_id);
        tile_regs_release();
        cb_out.push_back(1);
    }
}
