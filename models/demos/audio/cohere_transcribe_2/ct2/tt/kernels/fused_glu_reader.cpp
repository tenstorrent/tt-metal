// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused SwiGLU / GLU Reader (NCRISC, NOC0)
// Bank-Local Output partitioning: each core processes tid = bank_id + k * NUM_BANKS
// so BRISC writes 100% of output tiles locally to its own L1 bank (zero remote NOC writes!),
// while NCRISC streams first half `a` on NOC0 and BRISC streams second half `b` on NOC1!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t bank_id   = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt            = get_compile_time_arg_val(0); // output width in tiles (72, 24, or 128)
    constexpr uint32_t IN_TILE_BYTES = get_compile_time_arg_val(1); // 1088 (BFP8) or 2048 (BF16)
    constexpr uint32_t NUM_BANKS     = get_compile_time_arg_val(2); // 110
    constexpr auto in_args = TensorAccessorArgs<3>();

    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_a  = 0;
    constexpr uint32_t BLK   = 8;
    constexpr uint32_t W2    = 2u * Wt;
    constexpr uint32_t D_ROW = NUM_BANKS / Wt;
    constexpr uint32_t D_COL = NUM_BANKS % Wt;

    const auto in_acc = TensorAccessor(in_args, in_addr);

    uint32_t row = bank_id / Wt;
    uint32_t col = bank_id - row * Wt;
    uint32_t row_base = row * W2;

    for (uint32_t done = 0; done < num_tiles; ) {
        uint32_t cnt = num_tiles - done;
        if (cnt > BLK) cnt = BLK;
        cb_reserve_back(cb_a, cnt);
        uint32_t dst = get_write_ptr(cb_a);
        for (uint32_t i = 0; i < cnt; ++i) {
            noc_async_read_page(row_base + col, in_acc, dst);
            dst += IN_TILE_BYTES;
            col += D_COL;
            row_base += D_ROW * W2;
            if (col >= Wt) {
                col -= Wt;
                row_base += W2;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, cnt);
        done += cnt;
    }
}
