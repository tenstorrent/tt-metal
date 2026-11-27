// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A cell on the raw stream: pass 1 per K-block the hidden band block (DRAM) and the multicast wk block; pass 2 the band
// again (no read) and the multicast weights_proj block (the op's order).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "stream.hpp"

void kernel_main() {
    constexpr uint32_t lookahead = get_compile_time_arg_val(0);
    constexpr bool HS = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t credit_sem = get_compile_time_arg_val(2);
    constexpr uint32_t data_sem = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t wk_blk = get_compile_time_arg_val(5);
    constexpr uint32_t cb_wp = get_compile_time_arg_val(6);
    constexpr uint32_t wp_blk = get_compile_time_arg_val(7);
    constexpr uint32_t nkb = get_compile_time_arg_val(8);
    constexpr uint32_t cb_hidden = get_compile_time_arg_val(9);
    constexpr uint32_t kb_a = get_compile_time_arg_val(10);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(11);
    constexpr uint32_t hidden_tile_bytes = get_compile_time_arg_val(12);
    constexpr bool HIDDEN = get_compile_time_arg_val(13) != 0;
    constexpr uint32_t ring = get_compile_time_arg_val(14);
    constexpr auto hidden_args = TensorAccessorArgs<15>();

    const uint32_t sender_x = get_arg_val<uint32_t>(0);
    const uint32_t sender_y = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const auto hidden = TensorAccessor(hidden_args, get_common_arg_val<uint32_t>(0), hidden_tile_bytes);

    mcs::Receiver<2> rx{
        {mcs::RecvClass{cb_wk, wk_blk, nkb}, mcs::RecvClass{cb_wp, wp_blk, nkb}},
        sender_x,
        sender_y,
        credit_sem,
        ring,
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(data_sem)),
        2 * nkb,
        lookahead,
        HS};
    uint32_t g = 0;
    for (uint32_t kb = 0; kb < nkb; ++kb, ++g) {
        cb_reserve_back(cb_hidden, kb_a);
        if constexpr (HIDDEN) {
            const uint32_t dst = get_write_ptr(cb_hidden);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t kk = 0; kk < kb_a; ++kk) {
                    noc_async_read_tile((r0 + i) * Kt_a + kb * kb_a + kk, hidden, dst + kk * hidden_tile_bytes);
                }
            }
        }
        rx.receive(g);
        noc_async_read_barrier();
        cb_push_back(cb_hidden, kb_a);
    }
    for (uint32_t kb = 0; kb < nkb; ++kb, ++g) {
        cb_reserve_back(cb_hidden, kb_a);
        cb_push_back(cb_hidden, kb_a);
        rx.receive(g);
    }
    rx.finish();
}
