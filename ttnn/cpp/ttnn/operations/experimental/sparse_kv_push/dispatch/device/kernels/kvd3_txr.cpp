// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch TX(d, l) reader (NCRISC; the BRISC writer, kvd3_tx.cpp, owns the fabric connection). The choice
// is the TX core's TRISC's (kvd3_txr_trisc.cpp): it queues commands in L1, which this kernel carries out in order:
//   0 read: NoC-read a producer's published staging slot into the next free ring buffer; once the read has landed,
//     free the slot on its producer, stamp the buffer (KVD_SEQ) and hand it to the writer with its destination;
//   1 END: hand over an END(c) buffer for one neighbour worker, behind every read before it;
//   2 done: every class closed and credited back.

#include "api/dataflow/dataflow_api.h"
#include "kvd3_common.hpp"

#include <cstdint>

using namespace kvd;
using namespace kvd3;

void kernel_main() {
    constexpr uint32_t L = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(5);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(6);
    constexpr uint32_t cb_send = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rq = get_compile_time_arg_val(8);
    constexpr uint32_t sem_go = get_compile_time_arg_val(9);
    constexpr uint32_t sem_filled = get_compile_time_arg_val(10);
    constexpr uint32_t sem_drained = get_compile_time_arg_val(11);
    constexpr uint32_t sem_rdone = get_compile_time_arg_val(12);
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
    constexpr uint32_t rows_off = slot_rows_offset(B);
    static_assert(kRing <= 15, "reads use transaction id 1 + buffer (ids 1..15)");

    if (get_arg_val<uint32_t>(0) == 0) {
        return;  // (another chip's TX core)
    }
    const uint32_t d = get_arg_val<uint32_t>(1);
    const uint32_t l = get_arg_val<uint32_t>(2);
    uint32_t prod_x[P + 4 * K], prod_y[P + 4 * K];  // producers: planners (common args), then my W(f, l, k) (absent: 0)
    for (uint32_t p = 0; p < P; ++p) {
        prod_x[p] = get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * p);
        prod_y[p] = get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * p + 1);
    }
    for (uint32_t p = P; p < P + 4 * K; ++p) {
        prod_x[p] = get_arg_val<uint32_t>(3 + 2 * (p - P));
        prod_y[p] = get_arg_val<uint32_t>(4 + 2 * (p - P));
    }
    const uint32_t ctrl = get_write_ptr(cb_ctrl);

    // the writer releases this kernel once the chip barrier is passed (the control block is zeroed)
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go));
    while (*go == 0) {
    }
    // the chooser's command queue, emptied, then the chooser released
    const uint32_t rq = align64(get_write_ptr(cb_rq));
    auto* rqh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rq);
    rqh[kRqProduced] = 0;
    rqh[kRqConsumed] = 0;
    cb_reserve_back(cb_rq, 1);
    cb_push_back(cb_rq, 1);

    auto* drained_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_drained));
    auto* filled_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_filled));
    const uint32_t stage_base = align64(get_write_ptr(cb_stage));
    const uint32_t send_l1 = align64(get_write_ptr(cb_send));
    auto buf_l1 = [&](uint32_t i) { return send_l1 + i * sbytes; };
    auto* desc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(desc_l1(send_l1, sbytes));

    uint32_t pend_seq[kRing], pend_p[kRing], pend_c[kRing];
    // KVD_SEQ: stamp a buffer whose contents are final (header word 3 and its last 16 B)
    auto stamp = [&](uint32_t i, uint32_t n, bool end) {
#ifdef KVD_SEQ
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_l1(i))[kHdrSeq] = pend_seq[i];
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_l1(i) + seq_trailer(B, row_bytes, n, end))[0] = pend_seq[i];
#endif
    };
    (void)stamp;
    uint32_t filled = 0;  // buffers handed to the writer
    uint32_t issued = 0;  // buffers chosen (reads issued): filled..issued-1 are in flight
    uint32_t rq_cons = 0, rq_prod = 0;
    bool rq_done = false;
    while (!rq_done || filled != issued) {
        // hand buffers over in ring order as soon as their own read (transaction id 1 + buffer) has landed
        while (filled != issued) {
            const uint32_t i = filled % kRing;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + i)) {
                break;
            }
            const uint32_t p = pend_p[i], c = pend_c[i];
            const uint32_t freed_word = c == 0 ? p_freed(d * L + l) : w_freed(d, c);
            noc_semaphore_inc(get_noc_addr(prod_x[p], prod_y[p], ctrl + freed_word * 4), 1);
            const uint32_t entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_l1(i))[kHdrEntries];
            stamp(i, entries, false);
            desc[i * 4 + 3] = rows_off + entries * row_bytes;
            *filled_w = ++filled;
        }
        // the chooser's commands, in order
        while (true) {
            if (rq_cons == rq_prod) {
                rq_prod = rqh[kRqProduced];
                asm volatile("fence" ::: "memory");
                if (rq_cons == rq_prod) {
                    break;
                }
            }
            const auto* e = rqh + kRqHdrWords + (rq_cons % kRqN) * kRqWords;
            const uint32_t type = e[0];
            if (type == 0) {
                if (issued - *drained_w >= kRing) {
                    break;
                }
                const uint32_t i = issued % kRing, p = e[1], c = e[2];
                desc[i * 4 + 0] = e[3];
                desc[i * 4 + 1] = c;
                desc[i * 4 + 2] = e[5];
                pend_seq[i] = e[6];
                pend_p[i] = p;
                pend_c[i] = c;
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(1 + i);
                noc_async_read(get_noc_addr(prod_x[p], prod_y[p], stage_base + e[4]), buf_l1(i), sbytes);
                ++issued;
            } else if (type == 1) {
                if (filled != issued || filled - *drained_w >= kRing) {
                    break;  // (behind every read: the buffers in flight go first)
                }
                const uint32_t i = filled % kRing;
                auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_l1(i));
                h[kHdrEntries] = 0;
                h[kHdrClass] = e[2];
                h[kHdrEnd] = 1;
                desc[i * 4 + 0] = e[3];
                desc[i * 4 + 1] = e[2];
                desc[i * 4 + 2] = e[5];
                pend_seq[i] = e[6];
                stamp(i, 0, true);
                desc[i * 4 + 3] = 64;
                *filled_w = ++filled;
                issued = filled;
            } else {
                rq_done = true;
            }
            rqh[kRqConsumed] = ++rq_cons;
        }
    }
    noc_async_read_set_trid(0);  // (the read command buffer's id outlives the kernel: leave it at the default)
    noc_async_atomic_barrier();  // the last frees have landed on their producers
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rdone)) = 1;
}
