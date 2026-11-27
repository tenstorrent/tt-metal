// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q receiver on the raw stream: per K-block this core's wq_b block (bank_stride map, as the op) and the multicast qr
// block, in the op's order (wq_b issued, qr acked and received, wq_b barrier).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "stream.hpp"
#include "../../../kernels/indexer_fused_q.hpp"

void kernel_main() {
    constexpr uint32_t lookahead = get_compile_time_arg_val(0);
    constexpr bool HS = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t credit_sem = get_compile_time_arg_val(2);
    constexpr uint32_t data_sem = get_compile_time_arg_val(3);
    constexpr uint32_t cb_qr = get_compile_time_arg_val(4);
    constexpr uint32_t blk = get_compile_time_arg_val(5);
    constexpr uint32_t nkb = get_compile_time_arg_val(6);
    constexpr bool WQB = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t cb_wqb = get_compile_time_arg_val(8);
    constexpr uint32_t kb_q = get_compile_time_arg_val(9);
    constexpr uint32_t C = get_compile_time_arg_val(10);
    constexpr uint32_t Nq_t = get_compile_time_arg_val(11);
    constexpr uint32_t wqb_tile_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t col_stride = get_compile_time_arg_val(13);
    constexpr uint32_t ring = get_compile_time_arg_val(14);
    constexpr auto wqb_args = TensorAccessorArgs<15>();

    const uint32_t sender_x = get_arg_val<uint32_t>(0);
    const uint32_t sender_y = get_arg_val<uint32_t>(1);
    const uint32_t n0 = get_arg_val<uint32_t>(2);
    const auto wqb = TensorAccessor(wqb_args, get_common_arg_val<uint32_t>(0), wqb_tile_bytes);

    mcs::Receiver<1> rx{
        {mcs::RecvClass{cb_qr, blk, nkb}},
        sender_x,
        sender_y,
        credit_sem,
        ring,
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(data_sem)),
        nkb,
        lookahead,
        HS};
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        cb_reserve_back(cb_wqb, kb_q * C);
        if constexpr (WQB) {
            indexer_fused::issue_wqb_block<kb_q, C, Nq_t, wqb_tile_bytes, col_stride>(
                wqb, n0, kb, get_write_ptr(cb_wqb));
        }
#ifdef MCS_SKIP_RECV
        cb_reserve_back(cb_qr, blk);
        cb_push_back(cb_qr, blk);
#else
        rx.receive(kb);
#endif
        noc_async_read_barrier();
        cb_push_back(cb_wqb, kb_q * C);
    }
    rx.finish();
}
