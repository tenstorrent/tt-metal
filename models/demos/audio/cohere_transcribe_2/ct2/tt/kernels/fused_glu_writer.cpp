// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused SwiGLU / GLU Writer + B-Reader (BRISC, NOC1)
// Bank-Local Output partitioning:
//   - Primes 2 blocks of `b` into 24-tile cb_b so TRISC never stalls waiting for `b`
//   - Streams next `b` block on NOC1 Read concurrently with writing completed `cb_out` block
//     LOCALLY as one contiguous burst directly to this core's own L1 bank (zero remote NOC writes!)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t bank_id   = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt             = get_compile_time_arg_val(0); // output width in tiles (72, 24, or 128)
    constexpr uint32_t IN_TILE_BYTES  = get_compile_time_arg_val(1); // 1088 (BFP8) or 2048 (BF16)
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(2); // 1088 (BFP8) or 2048 (BF16)
    constexpr uint32_t NUM_BANKS      = get_compile_time_arg_val(3); // 110
    constexpr auto in_args = TensorAccessorArgs<4>();

    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_b   = 1;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t BLK    = 8;
    constexpr uint32_t W2     = 2u * Wt;
    constexpr uint32_t D_ROW  = NUM_BANKS / Wt;
    constexpr uint32_t D_COL  = NUM_BANKS % Wt;

    const auto in_acc = TensorAccessor(in_args, in_addr);
    const uint64_t self_noc_base = get_noc_addr(my_x[noc_index], my_y[noc_index], out_addr);

    uint32_t row = bank_id / Wt;
    uint32_t col = bank_id - row * Wt;
    uint32_t row_base = row * W2 + Wt; // offset +Wt for second half `b`

    auto issue_b_read = [&](uint32_t cnt) {
        cb_reserve_back(cb_b, cnt);
        uint32_t dst = get_write_ptr(cb_b);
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
    };

    // Prime TWO blocks of `b` into 24-tile cb_b so TRISC never stalls
    uint32_t read_done = 0;
    for (uint32_t p = 0; p < 2 && read_done < num_tiles; ++p) {
        uint32_t cnt = num_tiles - read_done;
        if (cnt > BLK) cnt = BLK;
        issue_b_read(cnt);
        noc_async_read_barrier();
        cb_push_back(cb_b, cnt);
        read_done += cnt;
    }

    uint32_t done = 0;
    uint32_t out_off = 0;
    while (done < num_tiles) {
        uint32_t cur_cnt = num_tiles - done;
        if (cur_cnt > BLK) cur_cnt = BLK;

        uint32_t nxt_cnt = 0;
        if (read_done < num_tiles) {
            nxt_cnt = num_tiles - read_done;
            if (nxt_cnt > BLK) nxt_cnt = BLK;
            issue_b_read(nxt_cnt);
            read_done += nxt_cnt;
        }

        // 100% LOCAL L1 burst write directly to this core's own interleaved L1 bank!
        cb_wait_front(cb_out, cur_cnt);
        uint32_t src = get_read_ptr(cb_out);
        noc_async_write(src, self_noc_base + out_off, cur_cnt * OUT_TILE_BYTES);
        out_off += cur_cnt * OUT_TILE_BYTES;
        noc_async_writes_flushed();
        cb_pop_front(cb_out, cur_cnt);

        if (nxt_cnt > 0) {
            noc_async_read_barrier();
            cb_push_back(cb_b, nxt_cnt);
        }
        done += cur_cnt;
    }
    noc_async_write_barrier();
}
